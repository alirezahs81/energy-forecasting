"""
LightGBM model for time series forecasting.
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
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    logger.warning("LightGBM not installed. Install with: pip install lightgbm")


class LightGBMForecaster(BaseForecaster):
    """LightGBM forecaster for time series."""
    
    def __init__(
        self,
        name: str = "lightgbm",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM is not installed. Install with: pip install lightgbm")
        
        super().__init__(name, horizon, prediction_length, config)
        
        # LightGBM parameters
        self.params = {
            'objective': self.config.get('objective', 'regression'),
            'metric': self.config.get('metric', 'rmse'),
            'boosting_type': self.config.get('boosting_type', 'gbdt'),
            'num_leaves': self.config.get('num_leaves', 127),
            'learning_rate': self.config.get('learning_rate', 0.05),
            'feature_fraction': self.config.get('feature_fraction', 0.8),
            'bagging_fraction': self.config.get('bagging_fraction', 0.8),
            'bagging_freq': self.config.get('bagging_freq', 5),
            'verbose': self.config.get('verbose', -1),
            'n_estimators': self.config.get('n_estimators', 2000),
            'early_stopping_rounds': self.config.get('early_stopping_rounds', 100),
            'random_state': self.config.get('random_state', 42),
            'n_jobs': self.config.get('n_jobs', -1),
        }
        
        self.model: Optional[lgb.Booster] = None
        self.feature_importance_: Optional[np.ndarray] = None
        self.best_iteration: int = 0
    
    def _prepare_dataset(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        feature_names: Optional[List[str]] = None
    ) -> lgb.Dataset:
        """Create LightGBM Dataset."""
        if isinstance(X, pd.DataFrame):
            feature_names = feature_names or list(X.columns)
            data = X.values
        else:
            data = X
            feature_names = feature_names or [f'f{i}' for i in range(X.shape[1])]
        
        return lgb.Dataset(data, label=y, feature_name=feature_names, free_raw_data=False)
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'LightGBMForecaster':
        """Fit LightGBM model."""
        logger.info(f"Fitting LightGBM for horizon {self.horizon}h")
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        else:
            self.feature_names = [f'f{i}' for i in range(X.shape[1])]
        
        # Prepare training data
        train_data = self._prepare_dataset(X, y, self.feature_names)
        
        # Prepare validation data
        valid_data = None
        if X_val is not None and y_val is not None:
            valid_data = self._prepare_dataset(X_val, y_val, self.feature_names)
        
        # Train
        self.model = lgb.train(
            self.params,
            train_data,
            valid_sets=[valid_data] if valid_data else [train_data],
            valid_names=['valid'] if valid_data else ['train'],
            num_boost_round=self.params['n_estimators'],
            callbacks=[
                lgb.early_stopping(self.params['early_stopping_rounds']),
                lgb.log_evaluation(100)
            ] if valid_data else [lgb.log_evaluation(100)]
        )
        
        self.best_iteration = self.model.best_iteration
        self.feature_importance_ = self.model.feature_importance(importance_type='gain')
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        # Training history
        self.training_history = {
            'best_iteration': [self.best_iteration],
            'train_samples': [len(X)],
        }
        
        if valid_data:
            self.training_history['val_score'] = [self.model.best_score['valid']['rmse']]
        
        logger.info(f"LightGBM fitted: best_iteration={self.best_iteration}")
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
        
        # For tabular models, we predict one step at a time for multi-step
        # This is a simplified version - in practice use recursive or direct multi-output
        if isinstance(X, pd.DataFrame):
            data = X.values
        else:
            data = X
        
        # Predict using best iteration
        preds = self.model.predict(data, num_iteration=self.best_iteration)
        
        return preds
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with prediction intervals using quantile regression."""
        # For prediction intervals, we'd need quantile models
        # This is a simplified version using residual std
        preds = self.predict(X, horizon, **kwargs)
        
        # Estimate uncertainty from training residuals (approximate)
        if 'residual_std' in self.training_history:
            std = self.training_history['residual_std'][0]
        else:
            std = 1.0  # Default
        
        from scipy import stats
        z = stats.norm.ppf(1 - alpha / 2)
        margin = z * std
        
        return preds, preds - margin, preds + margin
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'model_bytes': self.model.save_model_to_string() if self.model else None,
            'params': self.params,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance_.tolist() if self.feature_importance_ is not None else None,
            'best_iteration': self.best_iteration,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.params = state['params']
        self.feature_names = state['feature_names']
        self.feature_importance_ = np.array(state['feature_importance']) if state['feature_importance'] else None
        self.best_iteration = state['best_iteration']
        
        if state['model_bytes']:
            self.model = lgb.Booster(model_str=state['model_bytes'])
            self.is_fitted = True
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """Get feature importance as DataFrame."""
        if not self.is_fitted or self.feature_importance_ is None:
            return pd.DataFrame()
        
        imp = self.model.feature_importance(importance_type=importance_type)
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': imp
        }).sort_values('importance', ascending=False)
    
    def plot_importance(self, top_n: int = 20, **kwargs):
        """Plot feature importance."""
        if not LIGHTGBM_AVAILABLE:
            return
        lgb.plot_importance(self.model, max_num_features=top_n, **kwargs)
    
    def get_training_loss(self) -> Dict[str, List[float]]:
        """Get training loss history."""
        if not self.is_fitted:
            return {}
        return self.model.evals_result_


class MultiHorizonLightGBMForecaster:
    """Multi-horizon LightGBM forecaster."""
    
    def __init__(
        self,
        name: str = "lightgbm_multi",
        horizons: List[int] = None,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.horizons = horizons or [1, 6, 24, 168, 720, 2160]
        self.prediction_length = prediction_length
        self.config = config or {}
        self.models: Dict[int, LightGBMForecaster] = {}
        self.is_fitted = False
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'MultiHorizonLightGBMForecaster':
        for horizon in self.horizons:
            logger.info(f"Fitting LightGBM for horizon {horizon}h")
            model = LightGBMForecaster(
                name=f"lightgbm_h{horizon}",
                horizon=horizon,
                prediction_length=self.prediction_length,
                config=self.config
            )
            model.fit(X, y, X_val, y_val, **kwargs)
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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        import joblib
        save_dict = {
            'name': self.name,
            'horizons': self.horizons,
            'prediction_length': self.prediction_length,
            'config': self.config,
            'models': {h: m._get_model_state() for h, m in self.models.items()}
        }
        joblib.dump(save_dict, path)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'MultiHorizonLightGBMForecaster':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizons=data['horizons'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        for h, m_state in data['models'].items():
            m = LightGBMForecaster(name=f"lightgbm_h{h}", horizon=h, config=data['config'])
            m._set_model_state(m_state)
            model.models[h] = m
        
        model.is_fitted = True
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if LIGHTGBM_AVAILABLE:
        # Quick test
        np.random.seed(42)
        n = 1000
        X = np.random.randn(n, 10)
        y = X[:, 0] * 2 + X[:, 1] * -1 + np.random.randn(n) * 0.1
        
        split = int(n * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = LightGBMForecaster(horizon=1)
        model.fit(X_train, y_train, X_val, y_val)
        preds = model.predict(X_val)
        
        from sklearn.metrics import mean_squared_error
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        print(f"RMSE: {rmse:.4f}")
        print(f"Feature importance:\n{model.get_feature_importance().head(10)}")
    else:
        print("LightGBM not available")