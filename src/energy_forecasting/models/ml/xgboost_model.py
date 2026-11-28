"""
XGBoost model for time series forecasting.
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
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not installed. Install with: pip install xgboost")


class XGBoostForecaster(BaseForecaster):
    """XGBoost forecaster for time series."""
    
    def __init__(
        self,
        name: str = "xgboost",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed. Install with: pip install xgboost")
        
        super().__init__(name, horizon, prediction_length, config)
        
        # XGBoost parameters
        self.params = {
            'objective': self.config.get('objective', 'reg:squarederror'),
            'eval_metric': self.config.get('eval_metric', 'rmse'),
            'max_depth': self.config.get('max_depth', 8),
            'learning_rate': self.config.get('learning_rate', 0.05),
            'subsample': self.config.get('subsample', 0.8),
            'colsample_bytree': self.config.get('colsample_bytree', 0.8),
            'n_estimators': self.config.get('n_estimators', 2000),
            'early_stopping_rounds': self.config.get('early_stopping_rounds', 100),
            'verbosity': self.config.get('verbosity', 0),
            'random_state': self.config.get('random_state', 42),
            'n_jobs': self.config.get('n_jobs', -1),
            'tree_method': self.config.get('tree_method', 'hist'),
        }
        
        self.model: Optional[xgb.XGBRegressor] = None
        self.feature_importance_: Optional[np.ndarray] = None
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'XGBoostForecaster':
        """Fit XGBoost model."""
        logger.info(f"Fitting XGBoost for horizon {self.horizon}h")
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        else:
            self.feature_names = [f'f{i}' for i in range(X.shape[1])]
        
        # Create model
        self.model = xgb.XGBRegressor(**self.params)
        
        # Fit with early stopping
        eval_set = [(X_val, y_val)] if X_val is not None and y_val is not None else None
        
        self.model.fit(
            X, y,
            eval_set=eval_set,
            verbose=self.params.get('verbosity', 0) > 0,
        )
        
        self.feature_importance_ = self.model.feature_importances_
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        # Training history
        self.training_history = {
            'n_estimators': [self.model.n_estimators],
            'train_samples': [len(X)],
        }
        
        if eval_set:
            # Get best score
            results = self.model.evals_result()
            if 'validation_0' in results:
                self.training_history['val_rmse'] = results['validation_0']['rmse']
        
        logger.info(f"XGBoost fitted: n_estimators={self.model.n_estimators}")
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
        """Predict with prediction intervals (approximate)."""
        preds = self.predict(X, horizon, **kwargs)
        
        # Approximate using residual std
        if 'residual_std' in self.training_history:
            std = self.training_history['residual_std'][0]
        else:
            std = 1.0
        
        from scipy import stats
        z = stats.norm.ppf(1 - alpha / 2)
        margin = z * std
        
        return preds, preds - margin, preds + margin
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'model_bytes': self.model.get_booster().save_raw() if self.model else None,
            'params': self.params,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance_.tolist() if self.feature_importance_ is not None else None,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.params = state['params']
        self.feature_names = state['feature_names']
        self.feature_importance_ = np.array(state['feature_importance']) if state['feature_importance'] else None
        
        if state['model_bytes']:
            booster = xgb.Booster()
            booster.load_model(bytearray(state['model_bytes']))
            self.model = xgb.XGBRegressor(**self.params)
            self.model._Booster = booster
            self.is_fitted = True
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """Get feature importance as DataFrame."""
        if not self.is_fitted or self.feature_importance_ is None:
            return pd.DataFrame()
        
        # Get importance from booster
        booster = self.model.get_booster()
        importance = booster.get_score(importance_type=importance_type)
        
        # Map to feature names
        imp_df = pd.DataFrame({
            'feature': list(importance.keys()),
            'importance': list(importance.values())
        }).sort_values('importance', ascending=False)
        
        return imp_df
    
    def plot_importance(self, top_n: int = 20, **kwargs):
        """Plot feature importance."""
        if not XGBOOST_AVAILABLE:
            return
        xgb.plot_importance(self.model, max_num_features=top_n, **kwargs)
    
    def get_learning_curve(self) -> Dict[str, List[float]]:
        """Get learning curve."""
        if not self.is_fitted:
            return {}
        return self.model.evals_result()


class MultiHorizonXGBoostForecaster:
    """Multi-horizon XGBoost forecaster."""
    
    def __init__(
        self,
        name: str = "xgboost_multi",
        horizons: List[int] = None,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.horizons = horizons or [1, 6, 24, 168, 720, 2160]
        self.prediction_length = prediction_length
        self.config = config or {}
        self.models: Dict[int, XGBoostForecaster] = {}
        self.is_fitted = False
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'MultiHorizonXGBoostForecaster':
        for horizon in self.horizons:
            logger.info(f"Fitting XGBoost for horizon {horizon}h")
            model = XGBoostForecaster(
                name=f"xgboost_h{horizon}",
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
    def load(cls, path: Union[str, Path]) -> 'MultiHorizonXGBoostForecaster':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizons=data['horizons'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        for h, m_state in data['models'].items():
            m = XGBoostForecaster(name=f"xgboost_h{h}", horizon=h, config=data['config'])
            m._set_model_state(m_state)
            model.models[h] = m
        
        model.is_fitted = True
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if XGBOOST_AVAILABLE:
        # Quick test
        np.random.seed(42)
        n = 1000
        X = np.random.randn(n, 10)
        y = X[:, 0] * 2 + X[:, 1] * -1 + np.random.randn(n) * 0.1
        
        split = int(n * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = XGBoostForecaster(horizon=1)
        model.fit(X_train, y_train, X_val, y_val)
        preds = model.predict(X_val)
        
        from sklearn.metrics import mean_squared_error
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        print(f"RMSE: {rmse:.4f}")
        print(f"Feature importance:\n{model.get_feature_importance().head(10)}")
    else:
        print("XGBoost not available")