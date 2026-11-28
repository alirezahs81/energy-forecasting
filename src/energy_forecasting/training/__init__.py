"""
Training module for Energy Forecasting System.
"""
from energy_forecasting.training.trainer import ModelTrainer, train_pipeline
from energy_forecasting.training.cv import (
    cross_validate_model,
    cross_validate_multiple_models,
    compare_models,
    time_series_cv_score,
    compute_metrics
)
from energy_forecasting.training.hyperopt import (
    optimize_hyperparameters,
    get_param_space,
    HyperparameterOptimizer,
    optimize_ensemble_weights
)

__all__ = [
    # Trainer
    "ModelTrainer",
    "train_pipeline",
    # CV
    "cross_validate_model",
    "cross_validate_multiple_models",
    "compare_models",
    "time_series_cv_score",
    "compute_metrics",
    # Hyperopt
    "optimize_hyperparameters",
    "get_param_space",
    "HyperparameterOptimizer",
    "optimize_ensemble_weights",
]