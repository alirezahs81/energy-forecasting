"""
Hyperparameter optimization for forecasting models.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Callable
import logging
from copy import deepcopy

from energy_forecasting.config import get_config
from energy_forecasting.training.cv import time_series_cv_score

logger = logging.getLogger(__name__)


def optimize_hyperparameters(
    model_class: type,
    param_space: Dict[str, Any],
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    cv_splitter: Optional[Any] = None,
    n_trials: int = 50,
    timeout: int = 3600,
    scoring: str = 'neg_mean_absolute_error',
    direction: str = 'maximize',
    sampler: str = 'tpe',
    pruner: str = 'median',
    fixed_params: Optional[Dict[str, Any]] = None,
    **cv_kwargs
) -> Dict[str, Any]:
    """
    Optimize hyperparameters using Optuna.
    
    Args:
        model_class: Model class to optimize
        param_space: Dictionary defining parameter search space
        X, y: Training data
        cv_splitter: CV splitter
        n_trials: Number of trials
        timeout: Timeout in seconds
        scoring: Scoring metric
        direction: 'maximize' or 'minimize'
        sampler: Optuna sampler
        pruner: Optuna pruner
        fixed_params: Fixed parameters for model
        **cv_kwargs: Additional CV arguments
    
    Returns:
        Dictionary with best parameters and study
    """
    try:
        import optuna
    except ImportError:
        raise ImportError("Optuna not installed. Install with: pip install optuna")
    
    fixed_params = fixed_params or {}
    
    def objective(trial):
        # Sample parameters
        params = {}
        for param_name, param_config in param_space.items():
            if param_config['type'] == 'float':
                params[param_name] = trial.suggest_float(
                    param_name,
                    param_config['low'],
                    param_config['high'],
                    log=param_config.get('log', False)
                )
            elif param_config['type'] == 'int':
                params[param_name] = trial.suggest_int(
                    param_name,
                    param_config['low'],
                    param_config['high'],
                    log=param_config.get('log', False)
                )
            elif param_config['type'] == 'categorical':
                params[param_name] = trial.suggest_categorical(
                    param_name,
                    param_config['choices']
                )
        
        # Merge with fixed params
        all_params = {**fixed_params, **params}
        
        # Create model
        model = model_class(**all_params)
        
        # Evaluate
        score = time_series_cv_score(
            model, X, y, cv_splitter, scoring=scoring, **cv_kwargs
        )
        
        return score
    
    # Create study
    if sampler == 'tpe':
        sampler_obj = optuna.samplers.TPESampler(seed=42)
    elif sampler == 'random':
        sampler_obj = optuna.samplers.RandomSampler(seed=42)
    else:
        sampler_obj = optuna.samplers.TPESampler(seed=42)
    
    if pruner == 'median':
        pruner_obj = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    elif pruner == 'hyperband':
        pruner_obj = optuna.pruners.HyperbandPruner()
    else:
        pruner_obj = optuna.pruners.MedianPruner()
    
    study = optuna.create_study(
        direction=direction,
        sampler=sampler_obj,
        pruner=pruner_obj
    )
    
    # Optimize
    logger.info(f"Starting hyperparameter optimization for {model_class.__name__}")
    logger.info(f"Trials: {n_trials}, Timeout: {timeout}s")
    
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    
    logger.info(f"Optimization completed. Best value: {study.best_value}")
    logger.info(f"Best params: {study.best_params}")
    
    return {
        'best_params': study.best_params,
        'best_value': study.best_value,
        'study': study,
        'n_trials': len(study.trials),
    }


def get_param_space(model_type: str) -> Dict[str, Any]:
    """Get default parameter space for common model types."""
    
    spaces = {
        'lightgbm': {
            'num_leaves': {'type': 'int', 'low': 31, 'high': 255},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
            'feature_fraction': {'type': 'float', 'low': 0.4, 'high': 1.0},
            'bagging_fraction': {'type': 'float', 'low': 0.4, 'high': 1.0},
            'bagging_freq': {'type': 'int', 'low': 1, 'high': 10},
            'min_child_samples': {'type': 'int', 'low': 5, 'high': 100},
            'reg_alpha': {'type': 'float', 'low': 1e-8, 'high': 10.0, 'log': True},
            'reg_lambda': {'type': 'float', 'low': 1e-8, 'high': 10.0, 'log': True},
        },
        'xgboost': {
            'max_depth': {'type': 'int', 'low': 3, 'high': 12},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
            'subsample': {'type': 'float', 'low': 0.5, 'high': 1.0},
            'colsample_bytree': {'type': 'float', 'low': 0.5, 'high': 1.0},
            'min_child_weight': {'type': 'int', 'low': 1, 'high': 10},
            'reg_alpha': {'type': 'float', 'low': 1e-8, 'high': 10.0, 'log': True},
            'reg_lambda': {'type': 'float', 'low': 1e-8, 'high': 10.0, 'log': True},
        },
        'catboost': {
            'depth': {'type': 'int', 'low': 4, 'high': 10},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
            'l2_leaf_reg': {'type': 'float', 'low': 1e-2, 'high': 10.0, 'log': True},
            'bagging_temperature': {'type': 'float', 'low': 0.0, 'high': 1.0},
            'border_count': {'type': 'int', 'low': 32, 'high': 255},
        },
        'lstm': {
            'hidden_size': {'type': 'categorical', 'choices': [64, 128, 256, 512]},
            'num_layers': {'type': 'int', 'low': 1, 'high': 4},
            'dropout': {'type': 'float', 'low': 0.1, 'high': 0.5},
            'learning_rate': {'type': 'float', 'low': 1e-4, 'high': 1e-2, 'log': True},
            'batch_size': {'type': 'categorical', 'choices': [32, 64, 128]},
        },
        'nbeats': {
            'num_stacks': {'type': 'int', 'low': 5, 'high': 20},
            'num_blocks': {'type': 'int', 'low': 1, 'high': 5},
            'num_layers': {'type': 'int', 'low': 2, 'high': 6},
            'layer_width': {'type': 'categorical', 'choices': [128, 256, 512]},
            'dropout': {'type': 'float', 'low': 0.1, 'high': 0.3},
        },
        'tft': {
            'hidden_size': {'type': 'categorical', 'choices': [64, 128, 160, 256]},
            'lstm_layers': {'type': 'int', 'low': 1, 'high': 4},
            'num_attention_heads': {'type': 'categorical', 'choices': [2, 4, 8]},
            'dropout': {'type': 'float', 'low': 0.05, 'high': 0.2},
            'learning_rate': {'type': 'float', 'low': 1e-4, 'high': 1e-2, 'log': True},
        },
        'prophet': {
            'changepoint_prior_scale': {'type': 'float', 'low': 0.001, 'high': 0.5, 'log': True},
            'seasonality_prior_scale': {'type': 'float', 'low': 0.1, 'high': 20.0, 'log': True},
            'holidays_prior_scale': {'type': 'float', 'low': 0.1, 'high': 20.0, 'log': True},
        },
    }
    
    return spaces.get(model_type, {})


class HyperparameterOptimizer:
    """Class for managing hyperparameter optimization."""
    
    def __init__(
        self,
        model_class: type,
        param_space: Dict[str, Any],
        cv_splitter: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.model_class = model_class
        self.param_space = param_space
        self.cv_splitter = cv_splitter
        self.config = config or get_config().training.hyperopt
        self.study = None
        self.best_params = None
    
    def optimize(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        **kwargs
    ) -> Dict[str, Any]:
        """Run optimization."""
        n_trials = self.config.get('n_trials', 50)
        timeout = self.config.get('timeout', 3600)
        sampler = self.config.get('sampler', 'tpe')
        pruner = self.config.get('pruner', 'median')
        
        result = optimize_hyperparameters(
            self.model_class,
            self.param_space,
            X, y,
            cv_splitter=self.cv_splitter,
            n_trials=n_trials,
            timeout=timeout,
            sampler=sampler,
            pruner=pruner,
            **kwargs
        )
        
        self.study = result['study']
        self.best_params = result['best_params']
        
        return result
    
    def get_best_model(self, **fixed_params) -> Any:
        """Create model with best parameters."""
        if self.best_params is None:
            raise ValueError("No optimization run yet. Call optimize() first.")
        
        all_params = {**self.best_params, **fixed_params}
        return self.model_class(**all_params)
    
    def plot_optimization_history(self):
        """Plot optimization history."""
        if self.study is None:
            logger.warning("No study available")
            return
        
        try:
            import optuna.visualization as vis
            import plotly
            
            fig = vis.plot_optimization_history(self.study)
            fig.show()
        except ImportError:
            logger.warning("Plotly not installed. Cannot plot.")
    
    def plot_param_importance(self):
        """Plot parameter importance."""
        if self.study is None:
            return
        
        try:
            import optuna.visualization as vis
            fig = vis.plot_param_importances(self.study)
            fig.show()
        except ImportError:
            pass


def optimize_ensemble_weights(
    models: Dict[str, Any],
    X_val: Union[np.ndarray, pd.DataFrame],
    y_val: Union[np.ndarray, pd.Series],
    method: str = 'scipy',
    metric: str = 'mae',
    constraints: Optional[Dict] = None
) -> Dict[str, float]:
    """
    Optimize ensemble weights.
    
    Args:
        models: Dictionary of fitted models
        X_val, y_val: Validation data
        method: 'scipy', 'optuna', or 'grid'
        metric: Metric to optimize
        constraints: Optional constraints
    
    Returns:
        Dictionary of optimal weights
    """
    from scipy.optimize import minimize
    
    # Get predictions
    preds = {}
    for name, model in models.items():
        try:
            preds[name] = model.predict(X_val)
        except Exception as e:
            logger.warning(f"Model {name} failed: {e}")
            preds[name] = np.zeros_like(y_val)
    
    pred_matrix = np.column_stack([preds[name] for name in models.keys()])
    model_names = list(models.keys())
    
    def objective(weights):
        ensemble_pred = pred_matrix @ weights
        
        if metric == 'mae':
            return np.mean(np.abs(ensemble_pred - y_val))
        elif metric == 'mse':
            return np.mean((ensemble_pred - y_val) ** 2)
        elif metric == 'rmse':
            return np.sqrt(np.mean((ensemble_pred - y_val) ** 2))
        else:
            return np.mean(np.abs(ensemble_pred - y_val))
    
    n_models = len(model_names)
    x0 = np.ones(n_models) / n_models
    
    # Constraints
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = [(0.0, 1.0) for _ in range(n_models)]
    
    if constraints:
        if 'min_weight' in constraints:
            bounds = [(constraints['min_weight'], 1.0) for _ in range(n_models)]
        if 'max_weight' in constraints:
            bounds = [(b[0], constraints['max_weight']) for b in bounds]
    
    result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons)
    
    if result.success:
        weights = {name: float(w) for name, w in zip(model_names, result.x)}
        logger.info(f"Optimized weights: {weights} ({metric}: {result.fun:.4f})")
        return weights
    else:
        logger.warning("Optimization failed, using equal weights")
        return {name: 1.0/n_models for name in model_names}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy model
    class DummyModel:
        def __init__(self, learning_rate=0.1, n_estimators=100):
            self.learning_rate = learning_rate
            self.n_estimators = n_estimators
        
        def fit(self, X, y):
            return self
        
        def predict(self, X):
            return np.ones(len(X)) * (10 + self.learning_rate * 100)
    
    param_space = {
        'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
        'n_estimators': {'type': 'int', 'low': 50, 'high': 300},
    }
    
    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = 10 + np.random.randn(200) * 0.5
    
    # This would require optuna
    print("Param space:", get_param_space('lightgbm'))
    print("Optimization test skipped (requires optuna)")