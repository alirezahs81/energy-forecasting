# Monitoring Guide

## Overview

The Energy Forecasting System includes comprehensive monitoring built on the **Prometheus + Grafana + Alertmanager** stack.

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌──────────────┐
│   Application   │────▶│  Prometheus  │────▶│  Alertmanager │
│   (FastAPI)     │     │  (Metrics)   │     │  (Alerts)    │
└─────────────────┘     └──────────────┘     └──────┬───────┘
                                                     │
                        ┌──────────────┐             │
                        │   Grafana    │◀────────────┘
                        │  (Dashboards)│
                        └──────────────┘
```

## Metrics Collection

### Application Metrics (Port 8000/metrics)

The FastAPI application exposes metrics at `/metrics` endpoint.

#### Model Metrics
| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `energy_forecasting_model_mae` | Gauge | model, horizon, dataset | Mean Absolute Error |
| `energy_forecasting_model_rmse` | Gauge | model, horizon, dataset | Root Mean Squared Error |
| `energy_forecasting_model_mape` | Gauge | model, horizon, dataset | Mean Absolute Percentage Error |
| `energy_forecasting_model_r2` | Gauge | model, horizon, dataset | R-squared Score |
| `energy_forecasting_active_models` | Gauge | - | Number of loaded models |
| `energy_forecasting_model_load_seconds` | Histogram | model | Model load time |

#### Prediction Metrics
| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `energy_forecasting_prediction_latency_seconds` | Histogram | model | Prediction latency |
| `energy_forecasting_predictions_total` | Counter | model, status | Total predictions (success/error) |
| `energy_forecasting_batch_prediction_size` | Histogram | model | Batch request sizes |

#### API Metrics
| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `energy_forecasting_http_requests_total` | Counter | method, endpoint, status | HTTP requests |
| `energy_forecasting_http_latency_seconds` | Histogram | method, endpoint | HTTP latency |

#### System Metrics
| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `energy_forecasting_system_cpu_percent` | Gauge | - | CPU usage |
| `energy_forecasting_system_memory_bytes` | Gauge | - | Memory usage |
| `energy_forecasting_gpu_utilization_percent` | Gauge | device | GPU utilization |
| `energy_forecasting_gpu_memory_bytes` | Gauge | device | GPU memory |

#### Data Quality Metrics
| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `energy_forecasting_data_drift_score` | Gauge | detector, feature | Drift score (PSI, KS, JS) |
| `energy_forecasting_data_drift_detected` | Gauge | detector, feature | Drift detected (0/1) |
| `energy_forecasting_feature_statistics` | Gauge | feature, statistic | Feature stats (mean, std, etc.) |

#### Cache Metrics
| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `energy_forecasting_cache_hits_total` | Counter | cache_type | Cache hits |
| `energy_forecasting_cache_misses_total` | Counter | cache_type | Cache misses |

## Grafana Dashboards

### 1. Energy Forecasting - Model Performance
**UID:** `energy-forecasting-models`

Panels:
- MAE by Model/Horizon/Dataset (timeseries)
- RMSE by Model/Horizon/Dataset (timeseries)
- MAPE by Model/Horizon/Dataset (timeseries)
- R² by Model/Horizon/Dataset (timeseries)
- Drift Scores: PSI, KS, JS (gauges)
- Drift Detection Status (gauges)

### 2. Model Performance & API Health
**UID:** `energy-forecasting-performance`

Panels:
- Prediction Latency (P50, P95, P99)
- Error Rate by Model
- Prediction Throughput
- Active Models Count
- Model Load Time
- Cache Hit Rate
- HTTP Latency
- HTTP Request Rate
- System CPU/Memory

### 3. System Health
**UID:** `energy-forecasting-system-health`

Panels:
- Service Status (API, MLflow, Redis, Prometheus, Grafana, Alertmanager)
- CPU Usage by Instance
- Memory Usage by Instance
- Disk Usage
- GPU Utilization & Memory
- Container Network I/O
- Container CPU/Memory

## Alert Rules

### Critical Alerts (Immediate)
| Alert | Condition | Action |
|-------|-----------|--------|
| `APIDown` | `up{job="energy-forecasting-api"} == 0` | Page on-call |
| `APIHighErrorRate` | Error rate > 5% | Page on-call |
| `ModelNotLoaded` | Active models < 1 | Page on-call |
| `DiskSpaceLow` | Disk < 10% | Page on-call |

### Warning Alerts (Batched)
| Alert | Condition | Action |
|-------|-----------|--------|
| `APIHighLatency` | P95 latency > 1s | Slack #warnings |
| `ModelMAEDegraded` | Test MAE > 1.5x Val MAE | Slack #warnings |
| `DataDriftDetected` | PSI/KS/JS drift detected | Slack #warnings |
| `HighCPUUsage` | CPU > 85% | Slack #warnings |
| `HighMemoryUsage` | Memory > 85% | Slack #warnings |
| `NoRecentRetraining` | No retrain in 7 days | Slack #warnings |

### Info Alerts (Daily Digest)
| Alert | Condition | Action |
|-------|-----------|--------|
| `RetrainingTriggered` | Manual retraining started | Slack #info |
| `ContainerRestarted` | Container restarted | Slack #info |

## Alertmanager Configuration

### Receivers
1. **Default**: Email + Slack #alerts
2. **Critical**: Email + Slack #critical-alerts + PagerDuty
3. **Warning**: Email + Slack #warnings
4. **Info**: Email + Slack #info-alerts

### Routing
- Critical: Immediate, repeat every 1h
- Warning: Grouped 30s, repeat every 4h
- Info: Grouped 5m, repeat every 24h

### Inhibition
- Warning inhibited if Critical firing
- Info inhibited if Warning/Critical firing

## Custom Metrics

### Adding Custom Metrics

```python
from energy_forecasting.monitoring.metrics import (
    PREDICTION_COUNTER,
    PREDICTION_LATENCY,
    MODEL_MAE,
    update_model_metrics
)

# In your code
PREDICTION_COUNTER.labels(model='my_model', status='success').inc()
PREDICTION_LATENCY.labels(model='my_model').observe(0.05)

# Update model metrics after evaluation
metrics = evaluate_predictions(y_true, y_pred)
update_model_metrics('my_model', 24, 'test', metrics)
```

### Drift Metrics
```python
from energy_forecasting.monitoring.metrics import update_drift_metrics

update_drift_metrics('psi', 'Global_active_power', 0.15, True)
update_drift_metrics('ks', 'temp_celsius', 0.02, False)
```

### Feature Statistics
```python
from energy_forecasting.monitoring.metrics import update_feature_stats

stats = {
    'mean': 2.1,
    'std': 0.8,
    'min': 0.5,
    'max': 5.2,
    'missing_pct': 0.0
}
update_feature_stats('Global_active_power', stats)
```

## Grafana Setup

### Datasource
```yaml
# monitoring/grafana/datasources/prometheus.yaml
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
```

### Dashboard Provisioning
```yaml
# monitoring/grafana/dashboards.yaml
apiVersion: 1
providers:
  - name: 'Energy Forecasting'
    orgId: 1
    folder: 'Energy Forecasting'
    type: file
    disableDeletion: false
    updateIntervalSeconds: 30
    allowUiUpdates: true
    options:
      path: /etc/grafana/provisioning/dashboards
```

## Prometheus Configuration

### Scrape Configs
```yaml
# monitoring/prometheus/prometheus.yml
scrape_configs:
  - job_name: 'energy-forecasting-api'
    metrics_path: '/metrics'
    static_configs:
      - targets: ['api:8000']
    scrape_interval: 10s
```

### Alert Rules
```yaml
# monitoring/prometheus/alert_rules.yml
groups:
  - name: energy-forecasting-api
    rules:
      - alert: APIDown
        expr: up{job="energy-forecasting-api"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Energy Forecasting API is down"
```

## Log Aggregation

### Structured Logging
The application uses JSON-structured logging:

```json
{
  "timestamp": "2024-01-15T10:00:00Z",
  "level": "INFO",
  "logger": "energy_forecasting.training.trainer",
  "message": "Training completed for lightgbm",
  "model": "lightgbm",
  "training_time": 45.2,
  "val_mae": 0.45
}
```

### Log Levels
- `DEBUG`: Detailed debugging info
- `INFO`: General operational info
- `WARNING`: Potential issues
- `ERROR`: Errors that don't stop execution
- `CRITICAL`: Errors that stop execution

## Health Checks

### Liveness Probe
```http
GET /health
```
Returns 200 if service is running.

### Readiness Probe
```http
GET /health
```
Returns 200 if service is ready (models loaded).

### Custom Health Check
```python
# In your code
from energy_forecasting.serving.api import get_model

@app.get("/health/detailed")
async def detailed_health():
    models = list(model_registry.keys())
    return {
        "status": "healthy" if models else "degraded",
        "models_loaded": len(models),
        "models": models
    }
```

## Troubleshooting

### Metrics Not Appearing
1. Check `/metrics` endpoint responds
2. Verify Prometheus scrape config targets
3. Check Prometheus targets page
4. Verify network connectivity

### High Cardinality
- Avoid high-cardinality labels (user_id, request_id)
- Use histogram buckets instead of exact values
- Limit label values

### Alert Fatigue
- Tune thresholds based on historical data
- Use grouping and inhibition rules
- Regular alert review meetings

## Best Practices

1. **Metric Naming**: Use `subsystem_metric_unit` convention
2. **Label Design**: Low cardinality, meaningful names
3. **Histogram Buckets**: Appropriate for your latency distribution
4. **Alert Tuning**: Regular review, eliminate noise
5. **Dashboard Design**: One dashboard per concern, limit panels
6. **Retention**: 30d for metrics, 90d for alerts