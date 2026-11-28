"""
Evaluation module for Energy Forecasting System.
"""
from energy_forecasting.evaluation.metrics import (
    evaluate_predictions,
    evaluate_by_horizon,
    evaluate_by_period,
    diebold_mariano_test,
    prediction_interval_coverage,
    interval_score,
    evaluate_intervals,
    compute_residuals,
)
from energy_forecasting.evaluation.backtest import (
    Backtester,
    run_backtest,
    RollingForecastOrigin,
)
from energy_forecasting.evaluation.drift import (
    DriftDetector,
    PSIDriftDetector,
    KSDetector,
    ADWINDetector,
    JSDetector,
    ModelPerformanceDriftDetector,
    create_drift_detectors,
    check_all_drift,
)

__all__ = [
    # Metrics
    "evaluate_predictions",
    "evaluate_by_horizon",
    "evaluate_by_period",
    "diebold_mariano_test",
    "prediction_interval_coverage",
    "interval_score",
    "evaluate_intervals",
    "compute_residuals",
    # Backtest
    "Backtester",
    "run_backtest",
    "RollingForecastOrigin",
    # Drift
    "DriftDetector",
    "PSIDriftDetector",
    "KSDetector",
    "ADWINDetector",
    "JSDetector",
    "ModelPerformanceDriftDetector",
    "create_drift_detectors",
    "check_all_drift",
]