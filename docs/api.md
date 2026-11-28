# API Reference

## Base URL
```
http://localhost:8000
```

## Authentication
Currently no authentication required. For production, add API keys or OAuth2.

## Endpoints

### Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:00:00Z",
  "models_loaded": 3,
  "models": ["ensemble", "lightgbm", "xgboost"]
}
```

### Prometheus Metrics
```http
GET /metrics
```
Returns Prometheus-format metrics.

### List Models
```http
GET /models
```

**Response:**
```json
[
  {
    "name": "ensemble",
    "horizon": 24,
    "prediction_length": 24,
    "fitted": true,
    "fitted_at": "2024-01-15T10:00:00Z",
    "training_metrics": {"mae": 0.45, "rmse": 0.60}
  }
]
```

### Load Model
```http
POST /models/load/{model_name}
```

**Response:**
```json
{
  "status": "loaded",
  "model": "ensemble",
  "load_time": 0.5
}
```

### Unload Model
```http
POST /models/unload/{model_name}
```

### Single Prediction
```http
POST /predict
```

**Request Body:**
```json
{
  "model": "ensemble",
  "features": {
    "hour": 14,
    "day_of_week": 2,
    "month": 6,
    "temp_celsius": 22.5,
    "humidity_pct": 65,
    "wind_speed_kmh": 10,
    "Global_active_power_lag_1": 2.3,
    "Global_active_power_lag_24": 1.8,
    "Global_active_power_roll_24_mean": 2.1
  },
  "horizon": 24,
  "include_intervals": true,
  "alpha": 0.05
}
```

**Response:**
```json
{
  "predictions": [2.1, 2.2, 2.3, ...],
  "lower_bound": [1.8, 1.9, 2.0, ...],
  "upper_bound": [2.4, 2.5, 2.6, ...],
  "horizon": 24,
  "model": "ensemble",
  "latency_ms": 15.5,
  "timestamp": "2024-01-15T10:00:00Z"
}
```

### Batch Prediction
```http
POST /predict/batch
```

**Request Body:**
```json
{
  "model": "ensemble",
  "inputs": [
    {"hour": 14, "day_of_week": 2, "temp_celsius": 22.5},
    {"hour": 15, "day_of_week": 2, "temp_celsius": 23.0}
  ],
  "horizon": 24,
  "include_intervals": true,
  "alpha": 0.05
}
```

**Response:**
```json
{
  "predictions": [[2.1, 2.2, ...], [2.2, 2.3, ...]],
  "intervals": {
    "lower": [[1.8, 1.9, ...], [1.9, 2.0, ...]],
    "upper": [[2.4, 2.5, ...], [2.5, 2.6, ...]]
  },
  "horizon": 24,
  "model": "ensemble",
  "latency_ms": 25.3,
  "timestamp": "2024-01-15T10:00:00Z"
}
```

### Direct Forecast
```http
POST /forecast
```

**Request Body:**
```json
{
  "model": "ensemble",
  "series": [
    {"timestamp": "2024-01-15T10:00:00", "Global_active_power": 2.3, "temp_celsius": 20},
    {"timestamp": "2024-01-15T11:00:00", "Global_active_power": 2.5, "temp_celsius": 21},
    {"timestamp": "2024-01-15T12:00:00", "Global_active_power": 2.7, "temp_celsius": 22}
  ],
  "horizon": 24,
  "include_intervals": true
}
```

### Model Info
```http
GET /model/{model_name}/info
```

**Response:**
```json
{
  "name": "ensemble",
  "type": "WeightedAverageEnsemble",
  "horizon": 24,
  "prediction_length": 24,
  "fitted": true,
  "fitted_at": "2024-01-15T10:00:00Z",
  "params": {...},
  "feature_names": [...],
  "training_history": {...}
}
```

## Error Responses

All errors follow this format:
```json
{
  "detail": "Error message"
}
```

Common HTTP status codes:
- `200`: Success
- `400`: Bad Request (invalid input)
- `404`: Not Found (model not loaded)
- `422`: Validation Error
- `429`: Rate Limited
- `500`: Internal Server Error

## Rate Limiting
Default: 100 requests/minute per IP

Headers:
- `X-RateLimit-Limit`: Request limit
- `X-RateLimit-Remaining`: Remaining requests
- `X-RateLimit-Reset`: Unix timestamp when limit resets

## Example Usage

### Python
```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "model": "ensemble",
        "features": {
            "hour": 14,
            "day_of_week": 2,
            "temp_celsius": 22.5,
            "Global_active_power_lag_1": 2.3
        },
        "horizon": 24,
        "include_intervals": True
    }
)
print(response.json())

# Batch prediction
response = requests.post(
    "http://localhost:8000/predict/batch",
    json={
        "model": "ensemble",
        "inputs": [
            {"hour": 14, "temp_celsius": 22.5},
            {"hour": 15, "temp_celsius": 23.0}
        ],
        "horizon": 24
    }
)
print(response.json())
```

### cURL
```bash
# Health check
curl http://localhost:8000/health

# Predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ensemble",
    "features": {"hour": 14, "temp_celsius": 22.5},
    "horizon": 24,
    "include_intervals": true
  }'
```

## WebSocket (Future)
Real-time predictions via WebSocket (planned for v2.0).