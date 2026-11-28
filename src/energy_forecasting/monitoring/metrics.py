"""
Prometheus metrics for monitoring.
"""
from prometheus_client import Counter, Histogram, Gauge, Summary, CollectorRegistry
from typing import Dict, Optional

# Create custom registry for isolation
REGISTRY = CollectorRegistry()

# Model metrics
MODEL_LOAD_TIME = Histogram(
    'energy_forecasting_model_load_seconds',
    'Time spent loading model',
    ['model'],
    registry=REGISTRY
)

MODEL_PREDICTION_TIME = Histogram(
    'energy_forecasting_model_predict_seconds',
    'Time spent on model prediction',
    ['model', 'horizon'],
    registry=REGISTRY
)

ACTIVE_MODELS = Gauge(
    'energy_forecasting_active_models',
    'Number of currently loaded models',
    registry=REGISTRY
)

# Prediction metrics
PREDICTION_COUNTER = Counter(
    'energy_forecasting_predictions_total',
    'Total number of predictions',
    ['model', 'status'],  # status: success, error
    registry=REGISTRY
)

PREDICTION_LATENCY = Histogram(
    'energy_forecasting_prediction_latency_seconds',
    'Prediction latency',
    ['model'],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY
)

BATCH_PREDICTION_SIZE = Histogram(
    'energy_forecasting_batch_prediction_size',
    'Batch prediction request size',
    ['model'],
    registry=REGISTRY
)

# Data metrics
DATA_DRIFT_SCORE = Gauge(
    'energy_forecasting_data_drift_score',
    'Data drift score (PSI, KS, etc.)',
    ['detector', 'feature'],
    registry=REGISTRY
)

DATA_DRIFT_DETECTED = Gauge(
    'energy_forecasting_data_drift_detected',
    'Whether drift was detected',
    ['detector', 'feature'],
    registry=REGISTRY
)

FEATURE_STATISTICS = Gauge(
    'energy_forecasting_feature_statistics',
    'Feature statistics (mean, std, etc.)',
    ['feature', 'statistic'],
    registry=REGISTRY
)

# Model performance metrics
MODEL_MAE = Gauge(
    'energy_forecasting_model_mae',
    'Model MAE on validation/test',
    ['model', 'horizon', 'dataset'],  # dataset: val, test
    registry=REGISTRY
)

MODEL_RMSE = Gauge(
    'energy_forecasting_model_rmse',
    'Model RMSE on validation/test',
    ['model', 'horizon', 'dataset'],
    registry=REGISTRY
)

MODEL_MAPE = Gauge(
    'energy_forecasting_model_mape',
    'Model MAPE on validation/test',
    ['model', 'horizon', 'dataset'],
    registry=REGISTRY
)

MODEL_R2 = Gauge(
    'energy_forecasting_model_r2',
    'Model R2 on validation/test',
    ['model', 'horizon', 'dataset'],
    registry=REGISTRY
)

# Retraining metrics
RETRAIN_DURATION = Histogram(
    'energy_forecasting_retrain_duration_seconds',
    'Retraining duration',
    ['model', 'status'],  # status: success, failed
    registry=REGISTRY
)

RETRAIN_TRIGGER = Counter(
    'energy_forecasting_retrain_trigger_total',
    'Number of retraining triggers',
    ['trigger_type'],  # schedule, drift, manual
    registry=REGISTRY
)

# API metrics
HTTP_REQUESTS = Counter(
    'energy_forecasting_http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status'],
    registry=REGISTRY
)

HTTP_LATENCY = Histogram(
    'energy_forecasting_http_latency_seconds',
    'HTTP request latency',
    ['method', 'endpoint'],
    registry=REGISTRY
)

# System metrics
SYSTEM_MEMORY_USAGE = Gauge(
    'energy_forecasting_system_memory_bytes',
    'System memory usage',
    registry=REGISTRY
)

SYSTEM_CPU_USAGE = Gauge(
    'energy_forecasting_system_cpu_percent',
    'System CPU usage percent',
    registry=REGISTRY
)

GPU_MEMORY_USAGE = Gauge(
    'energy_forecasting_gpu_memory_bytes',
    'GPU memory usage',
    ['device'],
    registry=REGISTRY
)

GPU_UTILIZATION = Gauge(
    'energy_forecasting_gpu_utilization_percent',
    'GPU utilization percent',
    ['device'],
    registry=REGISTRY
)

# Cache metrics
CACHE_HITS = Counter(
    'energy_forecasting_cache_hits_total',
    'Cache hits',
    ['cache_type'],  # prediction, model
    registry=REGISTRY
)

CACHE_MISSES = Counter(
    'energy_forecasting_cache_misses_total',
    'Cache misses',
    ['cache_type'],
    registry=REGISTRY
)

# Queue metrics (for async processing)
QUEUE_SIZE = Gauge(
    'energy_forecasting_queue_size',
    'Task queue size',
    ['queue_name'],
    registry=REGISTRY
)

QUEUE_LATENCY = Histogram(
    'energy_forecasting_queue_latency_seconds',
    'Queue wait time',
    ['queue_name'],
    registry=REGISTRY
)


class MetricsCollector:
    """Convenience class for recording metrics."""
    
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or REGISTRY
        # Create metrics with this registry
        self._create_metrics()
    
    def _create_metrics(self):
        from prometheus_client import Counter, Histogram, Gauge
        
        self.http_requests = Counter(
            'http_requests_total',
            'Total HTTP requests',
            ['method', 'endpoint', 'status'],
            registry=self.registry
        )
        
        self.http_latency = Histogram(
            'http_latency_seconds',
            'HTTP request latency',
            ['method', 'endpoint'],
            registry=self.registry
        )
        
        self.prediction_errors = Counter(
            'prediction_errors_total',
            'Prediction errors',
            ['model', 'error_type'],
            registry=self.registry
        )
        
        self.drift_detected = Counter(
            'drift_detected_total',
            'Drift detection events',
            ['detector', 'feature'],
            registry=self.registry
        )
    
    def record_request(self, method: str, path: str, status: int, duration: float):
        """Record HTTP request."""
        self.http_requests.labels(method=method, endpoint=path, status=status).inc()
        self.http_latency.labels(method=method, endpoint=path).observe(duration)
    
    def record_error(self, method: str, path: str, error_type: str = 'unknown'):
        """Record error."""
        self.prediction_errors.labels(model=path, error_type=error_type).inc()
    
    def record_drift(self, detector: str, feature: str):
        """Record drift detection."""
        self.drift_detected.labels(detector=detector, feature=feature).inc()


def update_model_metrics(model_name: str, horizon: int, dataset: str, metrics: Dict[str, float]):
    """Update model performance metrics."""
    if 'mae' in metrics:
        MODEL_MAE.labels(model=model_name, horizon=horizon, dataset=dataset).set(metrics['mae'])
    if 'rmse' in metrics:
        MODEL_RMSE.labels(model=model_name, horizon=horizon, dataset=dataset).set(metrics['rmse'])
    if 'mape' in metrics:
        MODEL_MAPE.labels(model=model_name, horizon=horizon, dataset=dataset).set(metrics['mape'])
    if 'r2' in metrics:
        MODEL_R2.labels(model=model_name, horizon=horizon, dataset=dataset).set(metrics['r2'])


def update_drift_metrics(detector: str, feature: str, score: float, detected: bool):
    """Update drift metrics."""
    DATA_DRIFT_SCORE.labels(detector=detector, feature=feature).set(score)
    DATA_DRIFT_DETECTED.labels(detector=detector, feature=feature).set(1 if detected else 0)


def update_feature_stats(feature: str, stats: Dict[str, float]):
    """Update feature statistics."""
    for stat_name, value in stats.items():
        FEATURE_STATISTICS.labels(feature=feature, statistic=stat_name).set(value)


def get_registry() -> CollectorRegistry:
    """Get the Prometheus registry."""
    return REGISTRY


# Example usage
if __name__ == "__main__":
    from prometheus_client import generate_latest
    
    # Test metrics
    PREDICTION_COUNTER.labels(model='ensemble', status='success').inc()
    PREDICTION_LATENCY.labels(model='ensemble').observe(0.05)
    MODEL_MAE.labels(model='lightgbm', horizon=24, dataset='val').set(0.45)
    
    # Update drift
    update_drift_metrics('psi', 'Global_active_power', 0.15, True)
    update_drift_metrics('ks', 'temp_celsius', 0.02, False)
    
    # Update feature stats
    update_feature_stats('Global_active_power', {'mean': 2.1, 'std': 0.8, 'min': 0.5, 'max': 5.2})
    
    # Output metrics
    print(generate_latest().decode())