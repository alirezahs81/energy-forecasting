"""
Pydantic schemas for API requests and responses.
"""
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from pydantic import BaseModel, Field, model_validator


class PredictionRequest(BaseModel):
    """Single prediction request."""
    model: Optional[str] = Field(None, description="Model name (uses default if not specified)")
    features: Optional[Dict[str, float]] = Field(None, description="Feature dictionary for single prediction")
    series: Optional[List[Dict[str, Any]]] = Field(None, description="Time series data (list of feature dicts)")
    horizon: Optional[int] = Field(None, description="Forecast horizon (hours)", ge=1, le=8760)
    include_intervals: bool = Field(False, description="Include prediction intervals")
    alpha: Optional[float] = Field(0.05, description="Significance level for intervals", ge=0.001, le=0.5)

    @model_validator(mode='after')
    def check_input(self):
        if not self.features and not self.series:
            raise ValueError("Either 'features' or 'series' must be provided")
        return self


class PredictionResponse(BaseModel):
    """Single prediction response."""
    predictions: List[float] = Field(..., description="Predicted values")
    lower_bound: Optional[List[float]] = Field(None, description="Lower prediction interval")
    upper_bound: Optional[List[float]] = Field(None, description="Upper prediction interval")
    horizon: int = Field(..., description="Forecast horizon")
    model: str = Field(..., description="Model name used")
    latency_ms: float = Field(..., description="Prediction latency in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    model: Optional[str] = Field(None, description="Model name")
    inputs: List[Dict[str, float]] = Field(..., min_length=1, description="List of feature dictionaries")
    horizon: Optional[int] = Field(None, description="Forecast horizon", ge=1, le=8760)
    include_intervals: bool = Field(False, description="Include prediction intervals")
    alpha: Optional[float] = Field(0.05, description="Significance level", ge=0.001, le=0.5)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[List[float]] = Field(..., description="Predictions for each input")
    intervals: Optional[Dict[str, List[List[float]]]] = Field(None, description="Prediction intervals")
    horizon: int = Field(..., description="Forecast horizon")
    model: str = Field(..., description="Model name used")
    latency_ms: float = Field(..., description="Prediction latency in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")


class ModelInfo(BaseModel):
    """Model information."""
    name: str
    horizon: Optional[int]
    prediction_length: Optional[int]
    fitted: Optional[bool]
    fitted_at: Optional[str]
    training_metrics: Dict[str, float] = {}


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    models_loaded: int
    models: List[str]


class MetricsResponse(BaseModel):
    """Metrics response."""
    metrics: Dict[str, float]
    model: str
    period: str
    timestamp: str


class ModelLoadRequest(BaseModel):
    """Model load request."""
    model_name: str
    model_path: Optional[str] = None


class ModelLoadResponse(BaseModel):
    """Model load response."""
    status: str
    model: str
    load_time: Optional[float] = None


class DriftCheckRequest(BaseModel):
    """Drift detection request."""
    features: List[Dict[str, float]]
    detectors: Optional[List[str]] = None


class DriftCheckResponse(BaseModel):
    """Drift detection response."""
    overall_drift: bool
    detectors: Dict[str, Any]
    timestamp: str


class RetrainRequest(BaseModel):
    """Retrain trigger request."""
    model: str
    force: bool = False


class RetrainResponse(BaseModel):
    """Retrain response."""
    status: str
    model: str
    started_at: str
    estimated_duration: Optional[str] = None


# Feature Store Schemas
class FeatureVectorRequest(BaseModel):
    """Request for feature vector retrieval."""
    feature_service: str = Field("energy_forecasting_v1", description="Feature service name")
    entity_key: Dict[str, Any] = Field(..., description="Entity key (e.g., household_id, timestamp)")
    feature_names: Optional[List[str]] = Field(None, description="Specific features to retrieve")


class FeatureVectorResponse(BaseModel):
    """Response with feature vector."""
    features: Dict[str, Any]
    feature_service: str
    entity_key: Dict[str, Any]
    retrieved_at: str
    latency_ms: float
    source: str


class BatchFeatureVectorRequest(BaseModel):
    """Request for batch feature vector retrieval."""
    feature_service: str = Field("energy_forecasting_v1", description="Feature service name")
    entity_keys: Dict[str, List[Any]] = Field(..., description="Entity keys for batch retrieval")


class BatchFeatureVectorResponse(BaseModel):
    """Response with batch feature vectors."""
    features: Dict[str, List[Any]]
    feature_service: str
    entity_count: int
    retrieved_at: str
    latency_ms: float
    source: str


class FeatureStoreHealthResponse(BaseModel):
    """Feature store health check."""
    status: str
    offline_store: str
    online_store: str
    feature_views: int
    feature_services: int
    materialization_enabled: bool
    timestamp: str


# Enhanced Prediction Schemas
class EnhancedPredictionRequest(PredictionRequest):
    """Enhanced prediction request with feature store integration."""
    use_feature_store: bool = Field(True, description="Whether to enrich features from feature store")
    feature_service: str = Field("energy_forecasting_v1", description="Feature service to use for enrichment")
    entity_key: Optional[Dict[str, Any]] = Field(None, description="Entity key for feature store lookup")


# Example usage schemas
EXAMPLE_PREDICTION_REQUEST = {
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
        "Global_active_power_roll_24_mean": 2.1,
    },
    "horizon": 24,
    "include_intervals": True,
    "alpha": 0.05
}

EXAMPLE_BATCH_REQUEST = {
    "model": "ensemble",
    "inputs": [
        {"hour": 14, "day_of_week": 2, "temp_celsius": 22.5, "Global_active_power_lag_1": 2.3},
        {"hour": 15, "day_of_week": 2, "temp_celsius": 23.0, "Global_active_power_lag_1": 2.4},
    ],
    "horizon": 24
}

EXAMPLE_FORECAST_REQUEST = {
    "model": "ensemble",
    "series": [
        {"timestamp": "2024-01-15T10:00:00", "Global_active_power": 2.3, "temp_celsius": 20},
        {"timestamp": "2024-01-15T11:00:00", "Global_active_power": 2.5, "temp_celsius": 21},
        {"timestamp": "2024-01-15T12:00:00", "Global_active_power": 2.7, "temp_celsius": 22},
    ],
    "horizon": 24,
    "include_intervals": True
}

EXAMPLE_FEATURE_VECTOR_REQUEST = {
    "feature_service": "energy_forecasting_v1",
    "entity_key": {
        "household_id": "household_001",
        "timestamp": "2024-01-15T12:00:00"
    },
    "feature_names": ["hour", "day_of_week", "temp_celsius", "Global_active_power_lag_1", "Global_active_power_roll_24_mean"]
}

EXAMPLE_BATCH_FEATURE_REQUEST = {
    "feature_service": "energy_forecasting_v1",
    "entity_keys": {
        "household_id": ["household_001", "household_002"],
        "timestamp": ["2024-01-15T12:00:00", "2024-01-15T12:00:00"]
    }
}

EXAMPLE_ENHANCED_PREDICTION_REQUEST = {
    "model": "ensemble",
    "features": {
        "hour": 14,
        "day_of_week": 2,
        "temp_celsius": 22.5,
    },
    "horizon": 24,
    "include_intervals": True,
    "use_feature_store": True,
    "feature_service": "energy_forecasting_v1",
    "entity_key": {
        "household_id": "household_001",
        "timestamp": "2024-01-15T14:00:00"
    }
}