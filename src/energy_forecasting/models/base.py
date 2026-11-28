"""
Base model interface for all forecasting models.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for all forecasting models."""
    
    def __init__(
        self,
        name: str,
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.horizon = horizon
        self.prediction_length = prediction_length
        self.config = config or {}
        self.is_fitted = False
        self.fitted_at: Optional[datetime] = None
        self.training_history: Dict[str, List[float]] = {}
        self.feature_names: List[str] = []
        self.target_name: str = ""
    
    @abstractmethod
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'BaseForecaster':
        """Fit the model on training data."""
        pass
    
    @abstractmethod
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """Make predictions."""
        pass
    
    @abstractmethod
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with prediction intervals.
        
        Returns:
            Tuple of (predictions, lower_bound, upper_bound)
        """
        pass
    
    def forecast(
        self,
        steps: int,
        last_values: Optional[np.ndarray] = None,
        **kwargs
    ) -> np.ndarray:
        """Forecast future steps (for models that support it)."""
        raise NotImplementedError(f"{self.name} does not support direct forecasting")
    
    def save(self, path: Union[str, Path]):
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            'name': self.name,
            'horizon': self.horizon,
            'prediction_length': self.prediction_length,
            'config': self.config,
            'is_fitted': self.is_fitted,
            'fitted_at': self.fitted_at.isoformat() if self.fitted_at else None,
            'training_history': self.training_history,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'model_state': self._get_model_state(),
        }
        
        joblib.dump(save_dict, path)
        logger.info(f"Saved {self.name} model to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'BaseForecaster':
        """Load model from disk."""
        data = joblib.load(path)
        
        # Create instance
        model = cls(
            name=data['name'],
            horizon=data['horizon'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        # Restore state
        model.is_fitted = data['is_fitted']
        model.fitted_at = datetime.fromisoformat(data['fitted_at']) if data['fitted_at'] else None
        model.training_history = data['training_history']
        model.feature_names = data['feature_names']
        model.target_name = data['target_name']
        model._set_model_state(data['model_state'])
        
        logger.info(f"Loaded {model.name} model from {path}")
        return model
    
    @abstractmethod
    def _get_model_state(self) -> Dict[str, Any]:
        """Get model-specific state for serialization."""
        pass
    
    @abstractmethod
    def _set_model_state(self, state: Dict[str, Any]):
        """Restore model-specific state."""
        pass
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters (base config plus subclass attributes)."""
        params: Dict[str, Any] = {
            'name': self.name,
            'horizon': self.horizon,
            'prediction_length': self.prediction_length,
            **self.config
        }
        internal = {
            'is_fitted', 'fitted_at', 'training_history', 'feature_names',
            'target_name', 'models', 'horizons', 'config',
        }
        for key, value in vars(self).items():
            if not key.startswith('_') and key not in params \
                    and key not in internal and not callable(value):
                params[key] = value
        return params
    
    def set_params(self, **params) -> 'BaseForecaster':
        """Set model parameters (attribute if present, config otherwise)."""
        for key, value in params.items():
            if key in ['name', 'horizon', 'prediction_length'] or hasattr(self, key):
                setattr(self, key, value)
            else:
                self.config[key] = value
        return self
    
    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}', horizon={self.horizon}, fitted={self.is_fitted})"


class MultiHorizonForecaster(BaseForecaster):
    """Base class for models that natively support multiple horizons."""
    
    def __init__(
        self,
        name: str,
        horizons: List[int],
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        # Use max horizon as default
        super().__init__(name, horizon=max(horizons), prediction_length=prediction_length, config=config)
        self.horizons = horizons
        self.models: Dict[int, BaseForecaster] = {}  # One model per horizon
    
    @abstractmethod
    def fit_horizon(
        self,
        horizon: int,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> BaseForecaster:
        """Fit model for a specific horizon."""
        pass
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'MultiHorizonForecaster':
        """Fit models for all horizons."""
        for horizon in self.horizons:
            logger.info(f"Fitting {self.name} for horizon {horizon}h")
            self.models[horizon] = self.fit_horizon(horizon, X, y, X_val, y_val, **kwargs)
        
        self.is_fitted = True
        self.fitted_at = datetime.now()
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """Predict for specific horizon."""
        if horizon is None:
            horizon = self.horizon
        
        if horizon not in self.models:
            raise ValueError(f"Model not fitted for horizon {horizon}. Available: {list(self.models.keys())}")
        
        return self.models[horizon].predict(X, horizon=horizon, **kwargs)
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with intervals by delegating to the per-horizon model."""
        if horizon is None:
            horizon = self.horizon
        if horizon not in self.models:
            raise ValueError(
                f"Model not fitted for horizon {horizon}. Available: {list(self.models.keys())}"
            )
        sub = self.models[horizon]
        if hasattr(sub, 'predict_with_interval'):
            return sub.predict_with_interval(X, horizon=horizon, **kwargs)
        y_pred = sub.predict(X, horizon=horizon, **kwargs)
        return y_pred, y_pred, y_pred

    def predict_all_horizons(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        **kwargs
    ) -> Dict[int, np.ndarray]:
        """Predict for all fitted horizons."""
        return {h: self.predict(X, horizon=h, **kwargs) for h in self.horizons}
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'horizons': self.horizons,
            'models': {h: m._get_model_state() for h, m in self.models.items()}
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.horizons = state['horizons']
        for h, m_state in state['models'].items():
            # Recreate model for each horizon
            self.models[h] = self._create_horizon_model(h)
            self.models[h]._set_model_state(m_state)
    
    @abstractmethod
    def _create_horizon_model(self, horizon: int) -> BaseForecaster:
        """Create a new model instance for a specific horizon."""
        pass


# Import Tuple for type hints
from typing import Tuple