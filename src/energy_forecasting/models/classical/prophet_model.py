"""
Prophet model for time series forecasting.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
from pathlib import Path

from energy_forecasting.models.base import BaseForecaster

logger = logging.getLogger(__name__)


try:
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not installed. Install with: pip install prophet")


class ProphetForecaster(BaseForecaster):
    """Facebook Prophet forecaster with uncertainty intervals."""
    
    def __init__(
        self,
        name: str = "prophet",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not installed. Install with: pip install prophet")
        
        super().__init__(name, horizon, prediction_length, config)
        
        # Prophet-specific parameters
        self.changepoint_prior_scale = self.config.get('changepoint_prior_scale', 0.05)
        self.seasonality_prior_scale = self.config.get('seasonality_prior_scale', 10.0)
        self.holidays_prior_scale = self.config.get('holidays_prior_scale', 10.0)
        self.yearly_seasonality = self.config.get('yearly_seasonality', True)
        self.weekly_seasonality = self.config.get('weekly_seasonality', True)
        self.daily_seasonality = self.config.get('daily_seasonality', True)
        self.interval_width = self.config.get('interval_width', 0.95)
        
        # Additional regressors
        self.extra_regressors: List[str] = self.config.get('extra_regressors', [])
        
        self.model: Optional[Prophet] = None
        self.train_df: Optional[pd.DataFrame] = None
    
    def _prepare_prophet_df(
        self,
        y: Union[np.ndarray, pd.Series],
        X: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        timestamps: Optional[pd.DatetimeIndex] = None
    ) -> pd.DataFrame:
        """Convert data to Prophet format (ds, y, [regressors])."""
        if isinstance(y, pd.Series):
            y_values = y.values
            if timestamps is None:
                timestamps = y.index
        else:
            y_values = y
            if timestamps is None:
                timestamps = pd.date_range('2020-01-01', periods=len(y), freq='1H')
        
        df = pd.DataFrame({
            'ds': timestamps,
            'y': y_values
        })
        
        # Add extra regressors if provided
        if X is not None and self.extra_regressors:
            if isinstance(X, pd.DataFrame):
                for reg in self.extra_regressors:
                    if reg in X.columns:
                        df[reg] = X[reg].values
            elif isinstance(X, np.ndarray) and hasattr(self, 'feature_names'):
                for i, reg in enumerate(self.extra_regressors):
                    if i < X.shape[1]:
                        df[reg] = X[:, i]
        
        return df
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        timestamps: Optional[pd.DatetimeIndex] = None,
        **kwargs
    ) -> 'ProphetForecaster':
        """Fit Prophet model."""
        logger.info(f"Fitting Prophet model for horizon {self.horizon}h")
        
        # Store feature names for regressors
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        
        # Prepare training data
        train_df = self._prepare_prophet_df(y, X, timestamps)
        self.train_df = train_df.copy()
        
        # Create Prophet model
        self.model = Prophet(
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            holidays_prior_scale=self.holidays_prior_scale,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            interval_width=self.interval_width,
        )
        
        # Add extra regressors
        for reg in self.extra_regressors:
            if reg in train_df.columns:
                self.model.add_regressor(reg)
        
        # Add country holidays (France for UCI dataset)
        self.model.add_country_holidays(country_name='FR')
        
        # Fit
        self.model.fit(train_df)
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        self.training_history = {'train_samples': [len(train_df)]}
        
        logger.info("Prophet model fitted successfully")
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        timestamps: Optional[pd.DatetimeIndex] = None,
        **kwargs
    ) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        # Create future dataframe
        if timestamps is not None:
            future_dates = timestamps
        else:
            last_date = self.train_df['ds'].max()
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(hours=1),
                periods=horizon,
                freq='1H'
            )
        
        future_df = pd.DataFrame({'ds': future_dates})
        
        # Add regressors for future
        if X is not None and self.extra_regressors:
            if isinstance(X, pd.DataFrame):
                for reg in self.extra_regressors:
                    if reg in X.columns:
                        future_df[reg] = X[reg].values[:len(future_dates)]
        
        # Predict
        forecast = self.model.predict(future_df)
        
        return forecast['yhat'].values
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        timestamps: Optional[pd.DatetimeIndex] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with prediction intervals."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        # Create future dataframe
        if timestamps is not None:
            future_dates = timestamps
        else:
            last_date = self.train_df['ds'].max()
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(hours=1),
                periods=horizon,
                freq='1H'
            )
        
        future_df = pd.DataFrame({'ds': future_dates})
        
        # Add regressors
        if X is not None and self.extra_regressors:
            if isinstance(X, pd.DataFrame):
                for reg in self.extra_regressors:
                    if reg in X.columns:
                        future_df[reg] = X[reg].values[:len(future_dates)]
        
        # Predict
        forecast = self.model.predict(future_df)
        
        # Prophet uses interval_width, convert alpha
        interval_width = 1 - alpha
        if abs(interval_width - self.interval_width) > 0.01:
            logger.warning(f"Requested alpha={alpha} (interval={interval_width}), "
                          f"but model was fitted with interval_width={self.interval_width}")
        
        return (
            forecast['yhat'].values,
            forecast['yhat_lower'].values,
            forecast['yhat_upper'].values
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
            'model_json': self.model.serialize() if self.model else None,
            'train_df': self.train_df.to_json(date_format='iso') if self.train_df is not None else None,
            'extra_regressors': self.extra_regressors,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        if state['model_json']:
            self.model = Prophet().from_json(state['model_json'])
        if state['train_df']:
            self.train_df = pd.read_json(state['train_df'], convert_dates=['ds'])
        self.extra_regressors = state.get('extra_regressors', [])
        self.is_fitted = self.model is not None
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from Prophet (based on coefficient magnitude)."""
        if not self.is_fitted:
            return {}
        
        importance = {}
        for reg in self.extra_regressors:
            # Get regressor coefficient
            try:
                coef = self.model.params.get(f'beta_{reg}', 0)
                importance[reg] = float(np.mean(np.abs(coef)))
            except:
                importance[reg] = 0.0
        
        return importance
    
    def cross_validate(
        self,
        initial: str = '730 days',
        period: str = '180 days',
        horizon: str = '365 days'
    ) -> pd.DataFrame:
        """Run Prophet cross-validation."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        df_cv = cross_validation(
            self.model,
            initial=initial,
            period=period,
            horizon=horizon
        )
        return df_cv


class MultiHorizonProphetForecaster:
    """Multi-horizon Prophet forecaster (fits separate model per horizon)."""
    
    def __init__(
        self,
        name: str = "prophet_multi",
        horizons: List[int] = None,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.horizons = horizons or [1, 6, 24, 168, 720, 2160]
        self.prediction_length = prediction_length
        self.config = config or {}
        self.models: Dict[int, ProphetForecaster] = {}
        self.is_fitted = False
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        timestamps: Optional[pd.DatetimeIndex] = None,
        **kwargs
    ) -> 'MultiHorizonProphetForecaster':
        for horizon in self.horizons:
            logger.info(f"Fitting Prophet for horizon {horizon}h")
            model = ProphetForecaster(
                name=f"prophet_h{horizon}",
                horizon=horizon,
                prediction_length=self.prediction_length,
                config=self.config
            )
            model.fit(X, y, X_val, y_val, timestamps=timestamps, **kwargs)
            self.models[horizon] = model
        
        self.is_fitted = True
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        timestamps: Optional[pd.DatetimeIndex] = None,
        **kwargs
    ) -> np.ndarray:
        if horizon is None:
            horizon = max(self.horizons)
        
        if horizon not in self.models:
            # Find closest horizon
            horizon = min(self.horizons, key=lambda h: abs(h - horizon))
        
        return self.models[horizon].predict(X, horizon=horizon, timestamps=timestamps, **kwargs)
    
    def predict_all_horizons(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        timestamps: Optional[pd.DatetimeIndex] = None,
        **kwargs
    ) -> Dict[int, np.ndarray]:
        return {h: self.predict(X, horizon=h, timestamps=timestamps, **kwargs) for h in self.horizons}
    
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
    def load(cls, path: Union[str, Path]) -> 'MultiHorizonProphetForecaster':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizons=data['horizons'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        for h, m_state in data['models'].items():
            m = ProphetForecaster(name=f"prophet_h{h}", horizon=h, config=data['config'])
            m._set_model_state(m_state)
            model.models[h] = m
        
        model.is_fitted = True
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if PROPHET_AVAILABLE:
        # Quick test
        idx = pd.date_range('2020-01-01', periods=1000, freq='1H')
        y = pd.Series(np.sin(np.arange(1000) * 2 * np.pi / 168) + np.random.randn(1000) * 0.1, index=idx)
        X = pd.DataFrame({'temp': np.random.randn(1000) * 10 + 20}, index=idx)
        
        model = ProphetForecaster(horizon=24, config={'extra_regressors': ['temp']})
        model.fit(X, y, timestamps=idx)
        preds = model.predict(X[-24:], horizon=24, timestamps=idx[-24:])
        print(f"Predictions: {preds[:5]}")
    else:
        print("Prophet not available")