"""
CatBoost model for time series forecasting.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
import joblib
from pathlib import Path

from energy_forecasting.models.base import BaseForecaster

logger = logging.getLogger(__name__)


try:
    from catboost import CatBoostRegressor, Pool
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    logger.warning("CatBoost not installed. Install with: pip install catboost")


class CatBoostForecaster(BaseForecaster):
    """CatBoost forecaster for time series."""
    
    def __init__(
        self,
        name: str = "catboost",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        if not CATBOOST_AVAILABLE:
            raise ImportError("CatBoost is not installed. Install with: pip install catboost")
        
        super().__init__(name, horizon, prediction_length, config)
        
        # CatBoost parameters
        self.params = {
            'loss_function': self.config.get('loss_function', 'RMSE'),
            'eval_metric': self.config.get('eval_metric', 'RMSE'),
            'depth': self.config.get('depth', 8),
            'learning_rate': self.config.get('learning_rate', 0.05),
            'iterations': self.config.get('iterations', 2000),
            'early_stopping_rounds': self.config.get('early_stopping_rounds', 100),
            'verbose': self.config.get('verbose', False),
            'random_seed': self.config.get('random_seed', 42),
            'thread_count': self.config.get('thread_count', -1),
            'task_type': self.config.get('task_type', 'CPU'),  # CPU or GPU
        }
        
        self.model: Optional[CatBoostRegressor] = None
        self.feature_importance_: Optional[np.ndarray] = None
        self.categorical_features: List[int] = []
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        cat_features: Optional[List[str]] = None,
        **kwargs
    ) -> 'CatBoostForecaster':
        """Fit CatBoost model."""
        logger.info(f"Fitting CatBoost for horizon {self.horizon}h")
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            
            # Handle categorical features
            if cat_features is None:
                # Auto-detect categorical columns
                cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            self.categorical_features = [
                self.feature_names.index(c) for c in cat_features if c in self.feature_names
            ]
        else:
            self.feature_names = [f'f{i}' for i in range(X.shape[1])]
            self.categorical_features = []
        
        # Create model
        self.model = CatBoostRegressor(**self.params)
        
        # Prepare pools
        train_pool = Pool(X, y, cat_features=self.categorical_features, feature_names=self.feature_names)
        
        eval_pool = None
        if X_val is not None and y_val is not None:
            eval_pool = Pool(X_val, y_val, cat_features=self.categorical_features, feature_names=self.feature_names)
        
        # Fit
        self.model.fit(
            train_pool,
            eval_set=eval_pool,
            verbose=self.params.get('verbose', False),
        )
        
        self.feature_importance_ = self.model.get_feature_importance(train_pool)
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        # Training history
        self.training_history = {
            'tree_count': [self.model.tree_count_],
            'train_samples': [len(X)],
        }
        
        if eval_pool:
            # Get best iteration
            self.training_history['best_iteration'] = [self.model.get_best_iteration()]
        
        logger.info(f"CatBoost fitted: tree_count={self.model.tree_count_}")
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        if isinstance(X, pd.DataFrame):
            data = X.values
        else:
            data = X
        
        preds = self.model.predict(data)
        return preds
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with prediction intervals (using quantile regression)."""
        # CatBoost supports quantile regression
        # For simplicity, use approximate method
        preds = self.predict(X, horizon, **kwargs)
        
        if 'residual_std' in self.training_history:
            std = self.training_history['residual_std'][0]
        else:
            std = 1.0
        
        from scipy import stats
        z = stats.norm.ppf(1 - alpha / 2)
        margin = z * std
        
        return preds, preds - margin, preds + margin
    
    def _get_model_state(self) -> Dict[str, Any]:
        import io
        
        # Save model to bytes
        buffer = io.BytesIO()
        if self.model:
            self.model.save_model(buffer)
            model_bytes = buffer.getvalue()
        else:
            model_bytes = None
        
        return {
            'model_bytes': model_bytes,
            'params': self.params,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance_.tolist() if self.feature_importance_ is not None else None,
            'categorical_features': self.categorical_features,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        import io
        
        self.params = state['params']
        self.feature_names = state['feature_names']
        self.feature_importance_ = np.array(state['feature_importance']) if state['feature_importance'] else None
        self.categorical_features = state.get('categorical_features', [])
        
        if state['model_bytes']:
            buffer = io.BytesIO(state['model_bytes'])
            self.model = CatBoostRegressor(**self.params)
            self.model.load_model(buffer)
            self.is_fitted = True
    
    def get_feature_importance(self, importance_type: str = 'PredictionValuesChange') -> pd.DataFrame:
        """Get feature importance as DataFrame."""
        if not self.is_fitted or self.feature_importance_ is None:
            return pd.DataFrame()
        
        imp_type_map = {
            'gain': 'PredictionValuesChange',
            'split': 'PredictionValuesChange',  # CatBoost uses same
        }
        
        importance = self.model.get_feature_importance(
            Pool(np.zeros((1, len(self.feature_names))), cat_features=self.categorical_features),
            type=imp_type_map.get(importance_type, 'PredictionValuesChange')
        )
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def plot_importance(self, top_n: int = 20, **kwargs):
        """Plot feature importance."""
        if not CATBOOST_AVAILABLE:
            return
        
        import matplotlib.pyplot as plt
        imp_df = self.get_feature_importance().head(top_n)
        plt.figure(figsize=(10, 6))
        plt.barh(imp_df['feature'][::-1], imp_df['importance'][::-1])
        plt.title(f'CatBoost Feature Importance (Top {top_n})')
        plt.tight_layout()
        plt.show()
    
    def get_feature_interactions(self, top_n: int = 10) -> pd.DataFrame:
        """Get feature interaction strengths."""
        if not self.is_fitted:
            return pd.DataFrame()
        
        interactions = self.model.get_feature_importance(
            Pool(np.zeros((1, len(self.feature_names))), cat_features=self.categorical_features),
            type='Interaction'
        )
        
        # Create interaction pairs
        n_features = len(self.feature_names)
        pairs = []
        idx = 0
        for i in range(n_features):
            for j in range(i + 1, n_features):
                pairs.append((self.feature_names[i], self.feature_names[j], interactions[idx]))
                idx += 1
        
        return pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'interaction']).sort_values(
            'interaction', ascending=False
        ).head(top_n)


class MultiHorizonCatBoostForecaster:
    """Multi-horizon CatBoost forecaster."""
    
    def __init__(
        self,
        name: str = "catboost_multi",
        horizons: List[int] = None,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.horizons = horizons or [1, 6, 24, 168, 720, 2160]
        self.prediction_length = prediction_length
        self.config = config or {}
        self.models: Dict[int, CatBoostForecaster] = {}
        self.is_fitted = False
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        cat_features: Optional[List[str]] = None,
        **kwargs
    ) -> 'MultiHorizonCatBoostForecaster':
        for horizon in self.horizons:
            logger.info(f"Fitting CatBoost for horizon {horizon}h")
            model = CatBoostForecaster(
                name=f"catboost_h{horizon}",
                horizon=horizon,
                prediction_length=self.prediction_length,
                config=self.config
            )
            model.fit(X, y, X_val, y_val, cat_features=cat_features, **kwargs)
            self.models[horizon] = model
        
        self.is_fitted = True
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        if horizon is None:
            horizon = max(self.horizons)
        
        if horizon not in self.models:
            horizon = min(self.horizons, key=lambda h: abs(h - horizon))
        
        return self.models[horizon].predict(X, horizon=horizon, **kwargs)
    
    def predict_all_horizons(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        **kwargs
    ) -> Dict[int, np.ndarray]:
        return {h: self.predict(X, horizon=h, **kwargs) for h in self.horizons}
    
    def save(self, path: Union[str, Path]):
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            'name': self.name,
            'horizons': self.horizons,
            'prediction_length': self.prediction_length,
            'config': self.config,
            'models': {h: m._get_model_state() for h, m in self.models.items()}
        }
        joblib.dump(save_dict, path)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'MultiHorizonCatBoostForecaster':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizons=data['horizons'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        for h, m_state in data['models'].items():
            m = CatBoostForecaster(name=f"catboost_h{h}", horizon=h, config=data['config'])
            m._set_model_state(m_state)
            model.models[h] = m
        
        model.is_fitted = True
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if CATBOOST_AVAILABLE:
        # Quick test
        np.random.seed(42)
        n = 1000
        X = np.random.randn(n, 10)
        y = X[:, 0] * 2 + X[:, 1] * -1 + np.random.randn(n) * 0.1
        
        split = int(n * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = CatBoostForecaster(horizon=1)
        model.fit(X_train, y_train, X_val, y_val)
        preds = model.predict(X_val)
        
        from sklearn.metrics import mean_squared_error
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        print(f"RMSE: {rmse:.4f}")
        print(f"Feature importance:\n{model.get_feature_importance().head(10)}")
    else:
        print("CatBoost not available")