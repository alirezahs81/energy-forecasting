"""
ARIMA/SARIMA model for time series forecasting.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

from energy_forecasting.models.base import BaseForecaster

logger = logging.getLogger(__name__)


try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logger.warning("statsmodels not installed. Install with: pip install statsmodels")


class ARIMAForecaster(BaseForecaster):
    """ARIMA/SARIMA forecaster."""
    
    def __init__(
        self,
        name: str = "arima",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels is not installed. Install with: pip install statsmodels")
        
        super().__init__(name, horizon, prediction_length, config)
        
        # ARIMA parameters
        self.order = self.config.get('order', (2, 1, 2))
        self.seasonal_order = self.config.get('seasonal_order', (1, 1, 1, 24))
        self.trend = self.config.get('trend', 'c')
        self.enforce_stationarity = self.config.get('enforce_stationarity', True)
        self.enforce_invertibility = self.config.get('enforce_invertibility', True)
        
        # Whether to use SARIMAX (with exogenous) or ARIMA
        self.use_exog = self.config.get('use_exog', False)
        
        self.model = None
        self.fitted_model = None
        self.last_values = None
        self.exog_names: List[str] = []
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'ARIMAForecaster':
        """Fit ARIMA/SARIMA model."""
        logger.info(f"Fitting {'SARIMAX' if self.use_exog else 'ARIMA'} model for horizon {self.horizon}h")
        
        # Store feature names if using exog
        if self.use_exog and isinstance(X, pd.DataFrame):
            self.exog_names = list(X.columns)
        
        # Prepare target
        if isinstance(y, pd.Series):
            y_values = y.values
        else:
            y_values = y
        
        # Prepare exogenous
        exog = None
        if self.use_exog and X is not None:
            if isinstance(X, pd.DataFrame):
                exog = X.values
            else:
                exog = X
        
        # A constant/linear trend is invalid when differencing removes it;
        # statsmodels rejects trend='c' with d>0 or D>0.
        integration = self.order[1] + self.seasonal_order[1]
        trend = self.trend if integration == 0 else None

        # Create and fit model
        if self.use_exog and exog is not None:
            self.model = SARIMAX(
                y_values,
                exog=exog,
                order=self.order,
                seasonal_order=self.seasonal_order,
                trend=trend,
                enforce_stationarity=self.enforce_stationarity,
                enforce_invertibility=self.enforce_invertibility,
            )
        else:
            self.model = ARIMA(
                y_values,
                order=self.order,
                seasonal_order=self.seasonal_order,
                trend=trend,
                enforce_stationarity=self.enforce_stationarity,
                enforce_invertibility=self.enforce_invertibility,
            )
        
        # Fit with options
        # statsmodels >= 0.14 moved optimizer options into method_kwargs
        method_kwargs = {'maxiter': self.config.get('maxiter', 200)}
        self.fitted_model = self.model.fit(
            method_kwargs=method_kwargs,
        )
        
        # Store last values for forecasting
        self.last_values = y_values[-max(self.order[0], self.seasonal_order[0] * self.seasonal_order[3]):]
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        # Store training history
        self.training_history = {
            'aic': [self.fitted_model.aic],
            'bic': [self.fitted_model.bic],
            'hqic': [self.fitted_model.hqic],
            'train_samples': [len(y_values)]
        }
        
        logger.info(f"ARIMA fitted: AIC={self.fitted_model.aic:.2f}")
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
        
        # Prepare exogenous for prediction
        exog_future = None
        if self.use_exog and X is not None:
            if isinstance(X, pd.DataFrame):
                exog_future = X.values[:horizon]
            else:
                exog_future = X[:horizon]
        
        # Forecast
        forecast_result = self.fitted_model.forecast(
            steps=horizon,
            exog=exog_future,
        )
        
        return np.asarray(forecast_result)
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with prediction intervals."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        # Prepare exogenous
        exog_future = None
        if self.use_exog and X is not None:
            if isinstance(X, pd.DataFrame):
                exog_future = X.values[:horizon]
            else:
                exog_future = X[:horizon]
        
        # Get prediction intervals
        pred_int = self.fitted_model.get_forecast(
            steps=horizon,
            exog=exog_future,
        ).conf_int(alpha=alpha)
        
        predictions = self.predict(X, horizon=horizon)
        
        return (
            predictions,
            pred_int.iloc[:, 0].values,
            pred_int.iloc[:, 1].values
        )
    
    def forecast(
        self,
        steps: int,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs
    ) -> np.ndarray:
        """Forecast future steps."""
        return self.predict(X_future, horizon=steps, **kwargs)
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'fitted_params': self.fitted_model.params.tolist() if self.fitted_model else None,
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'last_values': self.last_values.tolist() if self.last_values is not None else None,
            'exog_names': self.exog_names,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.order = state['order']
        self.seasonal_order = state['seasonal_order']
        self.exog_names = state.get('exog_names', [])
        self.last_values = np.array(state['last_values']) if state['last_values'] else None
        
        # Recreate model with stored params
        # Note: This is a simplified restore - full restore requires more state
        self.is_fitted = state['fitted_params'] is not None
    
    def get_diagnostics(self) -> Dict[str, Any]:
        """Get model diagnostics."""
        if not self.is_fitted:
            return {}
        
        return {
            'summary': str(self.fitted_model.summary()),
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic,
            'hqic': self.fitted_model.hqic,
            'residuals': self.fitted_model.resid,
            'params': self.fitted_model.params.to_dict(),
        }
    
    @staticmethod
    def auto_arima(
        y: Union[np.ndarray, pd.Series],
        seasonal: bool = True,
        m: int = 24,
        max_p: int = 3,
        max_q: int = 3,
        max_P: int = 2,
        max_Q: int = 2,
        **kwargs
    ) -> Dict[str, Any]:
        """Auto ARIMA using pmdarima if available."""
        try:
            import pmdarima as pm
            
            model = pm.auto_arima(
                y,
                seasonal=seasonal,
                m=m,
                max_p=max_p,
                max_q=max_q,
                max_P=max_P,
                max_Q=max_Q,
                trace=True,
                error_action='ignore',
                suppress_warnings=True,
                **kwargs
            )
            
            return {
                'order': model.order,
                'seasonal_order': model.seasonal_order,
                'aic': model.aic(),
                'model': model
            }
        except ImportError:
            logger.warning("pmdarima not installed. Using default order.")
            return {
                'order': (2, 1, 2),
                'seasonal_order': (1, 1, 1, 24),
                'aic': None,
                'model': None
            }


class MultiHorizonARIMAForecaster:
    """Multi-horizon ARIMA forecaster."""
    
    def __init__(
        self,
        name: str = "arima_multi",
        horizons: List[int] = None,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.horizons = horizons or [1, 6, 24, 168]
        self.prediction_length = prediction_length
        self.config = config or {}
        self.models: Dict[int, ARIMAForecaster] = {}
        self.is_fitted = False
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'MultiHorizonARIMAForecaster':
        for horizon in self.horizons:
            logger.info(f"Fitting ARIMA for horizon {horizon}h")
            model = ARIMAForecaster(
                name=f"arima_h{horizon}",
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
    def load(cls, path: Union[str, Path]) -> 'MultiHorizonARIMAForecaster':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizons=data['horizons'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        for h, m_state in data['models'].items():
            m = ARIMAForecaster(name=f"arima_h{h}", horizon=h, config=data['config'])
            m._set_model_state(m_state)
            model.models[h] = m
        
        model.is_fitted = True
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if STATSMODELS_AVAILABLE:
        # Quick test
        idx = pd.date_range('2020-01-01', periods=500, freq='1H')
        y = pd.Series(np.sin(np.arange(500) * 2 * np.pi / 168) + np.random.randn(500) * 0.1, index=idx)
        X = pd.DataFrame({'temp': np.random.randn(500) * 10 + 20}, index=idx)
        
        model = ARIMAForecaster(horizon=24, config={'use_exog': True})
        model.fit(X, y)
        preds = model.predict(X[-24:], horizon=24)
        print(f"Predictions: {preds[:5]}")
        
        # Test auto_arima
        result = ARIMAForecaster.auto_arima(y[:300])
        print(f"Auto ARIMA order: {result['order']}")
    else:
        print("statsmodels not available")