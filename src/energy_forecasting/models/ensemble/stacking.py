"""
Ensemble methods for combining multiple forecasting models.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
import joblib
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import StackingRegressor
from sklearn.model_selection import cross_val_predict

from energy_forecasting.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class WeightedAverageEnsemble(BaseForecaster):
    """Simple weighted average ensemble."""
    
    def __init__(
        self,
        name: str = "weighted_ensemble",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, horizon, prediction_length, config)
        
        self.models: Dict[str, BaseForecaster] = {}
        self.weights: Dict[str, float] = {}
        self.optimize_weights = self.config.get('optimize_weights', True)
        self.weight_bounds = self.config.get('weight_bounds', (0, 1))
    
    def add_model(self, model: BaseForecaster, weight: float = 1.0):
        """Add a model to the ensemble."""
        self.models[model.name] = model
        self.weights[model.name] = weight
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'WeightedAverageEnsemble':
        """Fit all models and optionally optimize weights."""
        logger.info(f"Fitting WeightedAverageEnsemble with {len(self.models)} models")
        
        # Fit all models
        for name, model in self.models.items():
            logger.info(f"Fitting {name}...")
            model.fit(X, y, X_val, y_val, **kwargs)
        
        # Optimize weights on validation set
        if self.optimize_weights and X_val is not None and y_val is not None:
            self._optimize_weights(X_val, y_val)
        else:
            # Normalize weights
            total = sum(self.weights.values())
            if total > 0:
                self.weights = {k: v / total for k, v in self.weights.items()}
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        self.training_history = {
            'models': list(self.models.keys()),
            'weights': self.weights,
        }
        
        logger.info(f"Ensemble weights: {self.weights}")
        return self
    
    def _optimize_weights(
        self,
        X_val: Union[np.ndarray, pd.DataFrame],
        y_val: Union[np.ndarray, pd.Series]
    ):
        """Optimize ensemble weights using validation data."""
        from scipy.optimize import minimize
        
        # Get predictions from each model
        preds = {}
        for name, model in self.models.items():
            try:
                preds[name] = model.predict(X_val)
            except Exception as e:
                logger.warning(f"Model {name} failed to predict: {e}")
                preds[name] = np.zeros_like(y_val)
        
        pred_matrix = np.column_stack([preds[name] for name in self.models.keys()])
        model_names = list(self.models.keys())
        
        # Objective: minimize MAE
        def objective(weights):
            ensemble_pred = pred_matrix @ weights
            return np.mean(np.abs(ensemble_pred - y_val))
        
        # Constraints: weights sum to 1, bounds
        n_models = len(model_names)
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [self.weight_bounds for _ in range(n_models)]
        
        # Initial guess
        x0 = np.array([self.weights.get(name, 1.0/n_models) for name in model_names])
        x0 = x0 / x0.sum()
        
        result = minimize(
            objective, x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        if result.success:
            self.weights = {name: float(w) for name, w in zip(model_names, result.x)}
            logger.info(f"Optimized weights: {self.weights} (MAE: {result.fun:.4f})")
        else:
            logger.warning("Weight optimization failed, using equal weights")
            self.weights = {name: 1.0/n_models for name in model_names}
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """Predict using weighted average."""
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        predictions = []
        weights = []
        
        for name, model in self.models.items():
            try:
                pred = model.predict(X, horizon=horizon, **kwargs)
                predictions.append(pred)
                weights.append(self.weights.get(name, 0))
            except Exception as e:
                logger.warning(f"Model {name} failed to predict: {e}")
        
        if not predictions:
            raise ValueError("No models produced valid predictions")
        
        # Weighted average
        predictions = np.array(predictions)
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        return np.average(predictions, axis=0, weights=weights)
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with intervals (average of model intervals)."""
        horizon = horizon or self.horizon
        
        predictions = []
        lowers = []
        uppers = []
        weights = []
        
        for name, model in self.models.items():
            try:
                pred, lower, upper = model.predict_with_interval(
                    X, horizon=horizon, alpha=alpha, **kwargs
                )
                predictions.append(pred)
                lowers.append(lower)
                uppers.append(upper)
                weights.append(self.weights.get(name, 0))
            except Exception as e:
                logger.warning(f"Model {name} failed to predict with interval: {e}")
        
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        return (
            np.average(predictions, axis=0, weights=weights),
            np.average(lowers, axis=0, weights=weights),
            np.average(uppers, axis=0, weights=weights)
        )
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'weights': self.weights,
            'model_states': {name: m._get_model_state() for name, m in self.models.items()},
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.weights = state['weights']
        for name, m_state in state['model_states'].items():
            if name in self.models:
                self.models[name]._set_model_state(m_state)
    
    def save(self, path: Union[str, Path]):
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
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'WeightedAverageEnsemble':
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizon=data['horizon'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        model.is_fitted = data['is_fitted']
        model.fitted_at = pd.Timestamp(data['fitted_at']) if data['fitted_at'] else None
        model.training_history = data['training_history']
        model.feature_names = data['feature_names']
        model.target_name = data['target_name']
        model._set_model_state(data['model_state'])
        
        return model


class StackingEnsemble(BaseForecaster):
    """Stacking ensemble with meta-learner."""
    
    def __init__(
        self,
        name: str = "stacking_ensemble",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, horizon, prediction_length, config)
        
        self.base_models: Dict[str, BaseForecaster] = {}
        self.meta_learner = None
        self.meta_learner_type = self.config.get('meta_learner', 'ridge')
        self.cv_folds = self.config.get('cv_folds', 5)
        self.use_features_in_meta = self.config.get('use_features_in_meta', False)
    
    def add_model(self, model: BaseForecaster):
        """Add a base model."""
        self.base_models[model.name] = model
    
    def _create_meta_learner(self):
        """Create meta-learner."""
        if self.meta_learner_type == 'ridge':
            return Ridge(alpha=1.0, random_state=42)
        elif self.meta_learner_type == 'linear':
            return LinearRegression()
        else:
            raise ValueError(f"Unknown meta-learner: {self.meta_learner_type}")
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'StackingEnsemble':
        """Fit base models and meta-learner."""
        logger.info(f"Fitting StackingEnsemble with {len(self.base_models)} base models")
        
        # Fit base models
        for name, model in self.base_models.items():
            logger.info(f"Fitting {name}...")
            model.fit(X, y, X_val, y_val, **kwargs)
        
        # Generate meta-features using cross-validation on training data
        if X_val is not None and y_val is not None:
            # Use validation set for meta-features
            meta_X = self._get_meta_features(X_val)
            meta_y = y_val
        else:
            # Use CV predictions on training data
            meta_X, meta_y = self._get_cv_meta_features(X, y)
        
        # Fit meta-learner
        self.meta_learner = self._create_meta_learner()
        self.meta_learner.fit(meta_X, meta_y)
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        self.training_history = {
            'base_models': list(self.base_models.keys()),
            'meta_learner': self.meta_learner_type,
            'meta_coef': getattr(self.meta_learner, 'coef_', None).tolist() 
                if hasattr(self.meta_learner, 'coef_') else None,
        }
        
        logger.info(f"Stacking ensemble fitted with {self.meta_learner_type}")
        return self
    
    def _get_meta_features(
        self,
        X: Union[np.ndarray, pd.DataFrame]
    ) -> np.ndarray:
        """Get predictions from all base models as meta-features."""
        meta_features = []
        
        for name, model in self.base_models.items():
            try:
                pred = model.predict(X)
                meta_features.append(pred)
            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")
                meta_features.append(np.zeros(len(X)))
        
        meta_X = np.column_stack(meta_features)
        
        # Optionally include original features
        if self.use_features_in_meta:
            if isinstance(X, pd.DataFrame):
                meta_X = np.column_stack([meta_X, X.values])
            else:
                meta_X = np.column_stack([meta_X, X])
        
        return meta_X
    
    def _get_cv_meta_features(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get cross-validated predictions for meta-features."""
        from sklearn.model_selection import KFold
        
        n_samples = len(X)
        meta_features = np.zeros((n_samples, len(self.base_models)))
        
        kf = KFold(n_splits=self.cv_folds, shuffle=False)
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y[train_idx]
            
            # Fit each model on fold training data
            for i, (name, model) in enumerate(self.base_models.items()):
                # Clone model
                model_clone = self._clone_model(model)
                model_clone.fit(X_train, y_train)
                meta_features[val_idx, i] = model_clone.predict(X_val).ravel()
        
        return meta_features, y
    
    def _clone_model(self, model: BaseForecaster) -> BaseForecaster:
        """Clone a model with same parameters."""
        return model.__class__(
            name=model.name,
            horizon=model.horizon,
            prediction_length=model.prediction_length,
            config=model.config
        )
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        meta_X = self._get_meta_features(X)
        return self.meta_learner.predict(meta_X)
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Stacking doesn't naturally provide intervals
        preds = self.predict(X, horizon, **kwargs)
        
        # Approximate using base model intervals
        all_preds = []
        for name, model in self.base_models.items():
            try:
                p, _, _ = model.predict_with_interval(X, horizon, alpha, **kwargs)
                all_preds.append(p)
            except:
                pass
        
        if all_preds:
            std = np.std(all_preds, axis=0)
            from scipy import stats
            z = stats.norm.ppf(1 - alpha / 2)
            margin = z * std
            return preds, preds - margin, preds + margin
        
        # Fallback
        return preds, preds, preds
    
    def _get_model_state(self) -> Dict[str, Any]:
        import joblib
        import io
        
        meta_buffer = io.BytesIO()
        joblib.dump(self.meta_learner, meta_buffer)
        
        return {
            'meta_learner_bytes': meta_buffer.getvalue(),
            'meta_learner_type': self.meta_learner_type,
            'base_model_states': {name: m._get_model_state() for name, m in self.base_models.items()},
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        import joblib
        import io
        
        meta_buffer = io.BytesIO(state['meta_learner_bytes'])
        self.meta_learner = joblib.load(meta_buffer)
        self.meta_learner_type = state['meta_learner_type']
        
        for name, m_state in state['base_model_states'].items():
            if name in self.base_models:
                self.base_models[name]._set_model_state(m_state)
    
    def save(self, path: Union[str, Path]):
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
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'StackingEnsemble':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizon=data['horizon'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        model.is_fitted = data['is_fitted']
        model.fitted_at = pd.Timestamp(data['fitted_at']) if data['fitted_at'] else None
        model.training_history = data['training_history']
        model.feature_names = data['feature_names']
        model.target_name = data['target_name']
        model._set_model_state(data['model_state'])
        
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy models
    class DummyModel(BaseForecaster):
        def __init__(self, name, bias=0):
            super().__init__(name, horizon=1)
            self.bias = bias
        
        def fit(self, X, y, **kwargs):
            self.is_fitted = True
            return self
        
        def predict(self, X, **kwargs):
            return np.ones(len(X)) * self.bias
        
        def predict_with_interval(self, X, **kwargs):
            pred = self.predict(X)
            return pred, pred - 1, pred + 1
        
        def _get_model_state(self): return {'bias': self.bias}
        def _set_model_state(self, state): self.bias = state['bias']
    
    # Create ensemble
    ensemble = WeightedAverageEnsemble()
    ensemble.add_model(DummyModel("model1", bias=10), weight=0.6)
    ensemble.add_model(DummyModel("model2", bias=12), weight=0.4)
    
    X = np.zeros((10, 5))
    y = np.ones(10) * 11
    
    ensemble.fit(X, y)
    preds = ensemble.predict(X)
    print(f"Predictions: {preds[:5]}")
    print(f"Weights: {ensemble.weights}")