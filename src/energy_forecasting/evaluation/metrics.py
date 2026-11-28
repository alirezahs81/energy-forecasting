"""
Evaluation metrics for time series forecasting.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple
from scipy import stats

logger = None  # Will be set by import


def evaluate_predictions(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    metrics: Optional[List[str]] = None,
    sample_weight: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Comprehensive evaluation of predictions.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        metrics: List of metrics to compute (None = all)
        sample_weight: Optional sample weights
    
    Returns:
        Dictionary of metric names to values
    """
    global logger
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    if metrics is None:
        metrics = [
            'mae', 'mse', 'rmse', 'mape', 'smape', 
            'r2', 'mase', 'me', 'max_error',
            'median_ae', 'percentile_90', 'percentile_95'
        ]
    
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight).ravel()
    
    # Remove NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if sample_weight is not None:
        mask = mask & ~np.isnan(sample_weight)
    
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if sample_weight is not None:
        sample_weight = sample_weight[mask]
    
    if len(y_true) == 0:
        return {m: np.nan for m in metrics}
    
    results = {}
    
    for metric in metrics:
        try:
            if metric == 'mae':
                results[metric] = mean_absolute_error(y_true, y_pred, sample_weight)
            elif metric == 'mse':
                results[metric] = mean_squared_error(y_true, y_pred, sample_weight)
            elif metric == 'rmse':
                results[metric] = root_mean_squared_error(y_true, y_pred, sample_weight)
            elif metric == 'mape':
                results[metric] = mean_absolute_percentage_error(y_true, y_pred, sample_weight)
            elif metric == 'smape':
                results[metric] = symmetric_mean_absolute_percentage_error(y_true, y_pred, sample_weight)
            elif metric == 'r2':
                results[metric] = r2_score(y_true, y_pred, sample_weight)
            elif metric == 'mase':
                results[metric] = mean_absolute_scaled_error(y_true, y_pred, sample_weight)
            elif metric == 'me':
                results[metric] = mean_error(y_true, y_pred, sample_weight)
            elif metric == 'max_error':
                results[metric] = max_error(y_true, y_pred)
            elif metric == 'median_ae':
                results[metric] = median_absolute_error(y_true, y_pred, sample_weight)
            elif metric == 'percentile_90':
                results[metric] = percentile_error(y_true, y_pred, 90)
            elif metric == 'percentile_95':
                results[metric] = percentile_error(y_true, y_pred, 95)
            elif metric == 'coverage':
                results[metric] = np.nan  # Requires intervals
            else:
                results[metric] = np.nan
        except Exception as e:
            logger.warning(f"Metric {metric} failed: {e}")
            results[metric] = np.nan
    
    return results


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray, 
                        sample_weight: Optional[np.ndarray] = None) -> float:
    """Mean Absolute Error."""
    diff = np.abs(y_true - y_pred)
    if sample_weight is not None:
        return np.average(diff, weights=sample_weight)
    return np.mean(diff)


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray,
                       sample_weight: Optional[np.ndarray] = None) -> float:
    """Mean Squared Error."""
    diff = (y_true - y_pred) ** 2
    if sample_weight is not None:
        return np.average(diff, weights=sample_weight)
    return np.mean(diff)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray,
                            sample_weight: Optional[np.ndarray] = None) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred, sample_weight))


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray,
                                    sample_weight: Optional[np.ndarray] = None) -> float:
    """Mean Absolute Percentage Error."""
    denom = np.maximum(np.abs(y_true), 1e-8)
    ape = np.abs((y_true - y_pred) / denom) * 100
    if sample_weight is not None:
        return np.average(ape, weights=sample_weight)
    return np.mean(ape)


def symmetric_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray,
                                              sample_weight: Optional[np.ndarray] = None) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom = np.maximum(denom, 1e-8)
    smape = np.abs(y_true - y_pred) / denom * 200
    if sample_weight is not None:
        return np.average(smape, weights=sample_weight)
    return np.mean(smape)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray,
             sample_weight: Optional[np.ndarray] = None) -> float:
    """R-squared score."""
    ss_res = np.sum((y_true - y_pred) ** 2 * (sample_weight if sample_weight is not None else 1))
    ss_tot = np.sum((y_true - np.average(y_true, weights=sample_weight)) ** 2 * 
                    (sample_weight if sample_weight is not None else 1))
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def mean_absolute_scaled_error(y_true: np.ndarray, y_pred: np.ndarray,
                                sample_weight: Optional[np.ndarray] = None,
                                seasonality: int = 1) -> float:
    """Mean Absolute Scaled Error (MASE)."""
    # In-sample naive forecast
    if len(y_true) <= seasonality:
        return np.nan
    
    naive_forecast = np.roll(y_true, seasonality)
    naive_forecast[:seasonality] = y_true[:seasonality]
    
    mae_naive = mean_absolute_error(y_true[seasonality:], naive_forecast[seasonality:])
    mae_model = mean_absolute_error(y_true, y_pred, sample_weight)
    
    return mae_model / mae_naive if mae_naive > 0 else np.nan


def mean_error(y_true: np.ndarray, y_pred: np.ndarray,
               sample_weight: Optional[np.ndarray] = None) -> float:
    """Mean Error (bias)."""
    diff = y_true - y_pred
    if sample_weight is not None:
        return np.average(diff, weights=sample_weight)
    return np.mean(diff)


def max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Maximum absolute error."""
    return np.max(np.abs(y_true - y_pred))


def median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray,
                           sample_weight: Optional[np.ndarray] = None) -> float:
    """Median Absolute Error."""
    diff = np.abs(y_true - y_pred)
    if sample_weight is not None:
        # Weighted median
        sorted_idx = np.argsort(diff)
        sorted_diff = diff[sorted_idx]
        sorted_weights = sample_weight[sorted_idx]
        cumsum = np.cumsum(sorted_weights)
        median_idx = np.searchsorted(cumsum, cumsum[-1] / 2)
        return sorted_diff[median_idx]
    return np.median(diff)


def percentile_error(y_true: np.ndarray, y_pred: np.ndarray, percentile: float) -> float:
    """Percentile of absolute error."""
    return np.percentile(np.abs(y_true - y_pred), percentile)


def evaluate_by_horizon(
    y_true: Dict[int, np.ndarray],
    y_pred: Dict[int, np.ndarray],
    metrics: Optional[List[str]] = None
) -> Dict[int, Dict[str, float]]:
    """Evaluate predictions for multiple horizons."""
    results = {}
    
    for horizon in y_true.keys():
        if horizon in y_pred:
            results[horizon] = evaluate_predictions(
                y_true[horizon], y_pred[horizon], metrics
            )
    
    return results


def evaluate_by_period(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: np.ndarray,
    freq: str = 'D',
    metrics: Optional[List[str]] = None
) -> pd.DataFrame:
    """Evaluate predictions grouped by time period."""
    df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred,
        'timestamp': pd.to_datetime(timestamps)
    })
    df.set_index('timestamp', inplace=True)
    
    grouped = df.groupby(pd.Grouper(freq=freq))
    
    results = []
    for period, group in grouped:
        if len(group) > 0:
            metrics_dict = evaluate_predictions(
                group['y_true'].values, group['y_pred'].values, metrics
            )
            metrics_dict['period'] = period
            metrics_dict['n_samples'] = len(group)
            results.append(metrics_dict)
    
    return pd.DataFrame(results)


def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray,
    loss: str = 'square',
    h: int = 1
) -> Tuple[float, float]:
    """
    Diebold-Mariano test for predictive accuracy comparison.
    
    Returns:
        (statistic, p-value)
    """
    from scipy import stats
    
    e1 = y_true - y_pred1
    e2 = y_true - y_pred2
    
    if loss == 'square':
        d = e1**2 - e2**2
    elif loss == 'absolute':
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"Unknown loss: {loss}")
    
    # Newey-West HAC standard error
    n = len(d)
    d_mean = np.mean(d)
    
    # Autocovariances
    gamma = np.zeros(h + 1)
    for k in range(h + 1):
        gamma[k] = np.sum((d[:n-k] - d_mean) * (d[k:] - d_mean)) / n
    
    # Newey-West
    var_d = gamma[0] + 2 * np.sum([(1 - k/(h+1)) * gamma[k] for k in range(1, h+1)])
    
    if var_d <= 0:
        return 0.0, 1.0
    
    stat = d_mean / np.sqrt(var_d / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(stat)))
    
    return float(stat), float(p_value)


def prediction_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray
) -> float:
    """Prediction interval coverage probability."""
    covered = (y_true >= lower) & (y_true <= upper)
    return np.mean(covered)


def prediction_interval_width(
    lower: np.ndarray,
    upper: np.ndarray
) -> float:
    """Mean prediction interval width."""
    return np.mean(upper - lower)


def interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1
) -> float:
    """
    Interval score (Gneiting & Raftery, 2007).
    Lower is better.
    """
    width = upper - lower
    penalty_low = 2/alpha * (lower - y_true) * (y_true < lower)
    penalty_up = 2/alpha * (y_true - upper) * (y_true > upper)
    return np.mean(width + penalty_low + penalty_up)


def evaluate_intervals(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1
) -> Dict[str, float]:
    """Evaluate prediction intervals."""
    return {
        'coverage': prediction_interval_coverage(y_true, lower, upper),
        'expected_coverage': 1 - alpha,
        'mean_width': prediction_interval_width(lower, upper),
        'interval_score': interval_score(y_true, lower, upper, alpha),
    }


def compute_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, np.ndarray]:
    """Compute various residual diagnostics."""
    residuals = y_true - y_pred
    
    return {
        'residuals': residuals,
        'standardized': residuals / np.std(residuals) if np.std(residuals) > 0 else residuals,
        'acf': _autocorr(residuals),
        'pacf': _partial_autocorr(residuals),
        'ljung_box': _ljung_box_test(residuals),
        'jarque_bera': stats.jarque_bera(residuals) if len(residuals) > 2 else (np.nan, np.nan),
    }


def _autocorr(x: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Autocorrelation function."""
    n = len(x)
    x = x - np.mean(x)
    acf = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        if k < n:
            acf[k] = np.sum(x[:n-k] * x[k:]) / np.sum(x**2)
    return acf


def _partial_autocorr(x: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Partial autocorrelation (approximate via Yule-Walker)."""
    from scipy.linalg import solve_toeplitz
    
    acf = _autocorr(x, max_lag)
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0
    
    for k in range(1, max_lag + 1):
        if k == 1:
            pacf[k] = acf[1]
        else:
            # Yule-Walker
            R = acf[:k]
            r = acf[1:k+1]
            try:
                phi = solve_toeplitz((R, R[1:]), r)
                pacf[k] = phi[-1]
            except:
                pacf[k] = np.nan
    
    return pacf


def _ljung_box_test(x: np.ndarray, lags: int = 10) -> Tuple[float, float]:
    """Ljung-Box test for autocorrelation."""
    from scipy import stats
    
    n = len(x)
    acf = _autocorr(x, lags)
    
    lb_stat = n * (n + 2) * np.sum(acf[1:lags+1]**2 / (n - np.arange(1, lags+1)))
    p_value = 1 - stats.chi2.cdf(lb_stat, lags)
    
    return float(lb_stat), float(p_value)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Test
    np.random.seed(42)
    y_true = np.random.randn(100) * 10 + 50
    y_pred = y_true + np.random.randn(100) * 2
    
    metrics = evaluate_predictions(y_true, y_pred)
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Test DM test
    y_pred2 = y_true + np.random.randn(100) * 3
    stat, p = diebold_mariano_test(y_true, y_pred, y_pred2)
    print(f"\nDiebold-Mariano: stat={stat:.4f}, p={p:.4f}")