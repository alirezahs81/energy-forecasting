"""
FastAPI serving for energy forecasting models with Feature Store integration.
"""
import os
import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from starlette.responses import Response

from energy_forecasting.config import get_config
from energy_forecasting.models.base import BaseForecaster
from energy_forecasting.serving.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfo,
    HealthResponse,
    MetricsResponse,
)
from energy_forecasting.monitoring.metrics import (
    PREDICTION_COUNTER,
    PREDICTION_LATENCY,
    MODEL_LOAD_TIME,
    ACTIVE_MODELS,
)

# Feature Store imports
from energy_forecasting.feature_store.core import (
    FeatureStore, 
    get_feature_store, 
    FeatureStoreConfig,
    get_features_for_inference,
    get_batch_features_for_inference,
)
from energy_forecasting.feature_store.integration import FeatureStoreServingMixin

logger = logging.getLogger(__name__)


# Global model registry
model_registry: Dict[str, BaseForecaster] = {}
model_metadata: Dict[str, Dict] = {}

# Feature Store instance
feature_store: Optional[FeatureStore] = None
feature_store_mixin: Optional[FeatureStoreServingMixin] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global feature_store, feature_store_mixin
    
    # Startup
    logger.info("Starting Energy Forecasting API with Feature Store...")
    
    # Initialize Feature Store
    fs_config = FeatureStoreConfig(
        offline_store_type="parquet",
        offline_store_path="data/feature_store/offline",
        online_store_type="hybrid",  # Uses Redis with memory fallback
        redis_host=os.getenv("REDIS_HOST", "localhost"),
        redis_port=int(os.getenv("REDIS_PORT", "6379")),
        enable_materialization=False,  # Disable auto-materialization in serving
    )
    
    try:
        feature_store = FeatureStore(fs_config)
        feature_store.initialize()
        feature_store_mixin = FeatureStoreServingMixin(feature_store)
        logger.info("Feature Store initialized successfully")
    except Exception as e:
        logger.warning(f"Feature Store initialization failed: {e}. Continuing without feature store.")
        feature_store = None
        feature_store_mixin = None
    
    # Load models
    await load_models()
    logger.info("API started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")
    model_registry.clear()
    model_metadata.clear()
    
    if feature_store:
        await feature_store.async_close()
        logger.info("Feature Store closed")


def create_app() -> FastAPI:
    """Create FastAPI application."""
    config = get_config().serving
    
    app = FastAPI(
        title="Energy Forecasting API",
        description="Multi-horizon energy consumption forecasting with ensemble models and Feature Store",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if config.get('enable_docs', True) else None,
        redoc_url="/redoc" if config.get('enable_docs', True) else None,
    )
    
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Request logging middleware
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start_time = datetime.now()
        response = await call_next(request)
        duration = (datetime.now() - start_time).total_seconds()
        
        logger.info(
            f"{request.method} {request.url.path} - "
            f"Status: {response.status_code} - "
            f"Duration: {duration:.3f}s"
        )
        return response
    
    return app


app = create_app()


async def load_models():
    """Load models from registry."""
    config = get_config()
    registry_path = config.serving.get('model_registry', 'models/registry')
    
    # In production, load from MLflow or model registry
    # For now, models are loaded on-demand or via /models/load endpoint
    logger.info(f"Model registry path: {registry_path}")


def get_model(model_name: str = None) -> BaseForecaster:
    """Get model from registry."""
    config = get_config().serving
    default_model = config.get('default_model', 'ensemble')
    fallback_model = config.get('fallback_model', 'lightgbm')
    
    name = model_name or default_model
    
    if name not in model_registry:
        # Try fallback
        if fallback_model in model_registry:
            logger.warning(f"Model {name} not found, using fallback {fallback_model}")
            return model_registry[fallback_model]
        raise HTTPException(status_code=404, detail=f"Model {name} not loaded")
    
    return model_registry[name]


# ==================== Feature Store Endpoints ====================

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
    source: str  # "online", "offline", "mixed"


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


@app.get("/feature-store/health", response_model=FeatureStoreHealthResponse)
async def feature_store_health():
    """Feature store health check."""
    if not feature_store:
        return FeatureStoreHealthResponse(
            status="unavailable",
            offline_store="not_initialized",
            online_store="not_initialized",
            feature_views=0,
            feature_services=0,
            materialization_enabled=False,
            timestamp=datetime.now().isoformat()
        )
    
    try:
        # Check online store
        online_stats = await feature_store.online_store.get_stats("calendar_features")
        online_status = "healthy" if "error" not in online_stats else "degraded"
    except Exception:
        online_status = "unhealthy"
    
    return FeatureStoreHealthResponse(
        status="healthy",
        offline_store="parquet",
        online_store=online_status,
        feature_views=len(feature_store.list_feature_views()),
        feature_services=len(feature_store.list_feature_services()),
        materialization_enabled=feature_store.materialization_engine is not None,
        timestamp=datetime.now().isoformat()
    )


@app.post("/feature-store/features", response_model=FeatureVectorResponse)
async def get_feature_vector(request: FeatureVectorRequest):
    """
    Get feature vector for a single entity from feature store.
    Ultra-low latency endpoint for real-time inference.
    """
    if not feature_store:
        raise HTTPException(status_code=503, detail="Feature store not available")
    
    start_time = datetime.now()
    
    try:
        features = await feature_store.get_single_feature_vector(
            feature_service_name=request.feature_service,
            entity_key=request.entity_key,
        )
        
        latency = (datetime.now() - start_time).total_seconds() * 1000
        
        if features is None:
            raise HTTPException(status_code=404, detail="Features not found for entity")
        
        # Filter requested features
        if request.feature_names:
            features = {k: v for k, v in features.items() if k in request.feature_names}
        
        return FeatureVectorResponse(
            features=features,
            feature_service=request.feature_service,
            entity_key=request.entity_key,
            retrieved_at=datetime.now().isoformat(),
            latency_ms=latency,
            source="online",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Feature vector retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feature-store/features/batch", response_model=BatchFeatureVectorResponse)
async def get_batch_feature_vectors(request: BatchFeatureVectorRequest):
    """
    Get feature vectors for multiple entities from feature store.
    """
    if not feature_store:
        raise HTTPException(status_code=503, detail="Feature store not available")
    
    start_time = datetime.now()
    
    try:
        result = await feature_store.get_online_features(
            feature_service_name=request.feature_service,
            entity_keys=request.entity_keys,
        )
        
        latency = (datetime.now() - start_time).total_seconds() * 1000
        
        entity_count = len(next(iter(request.entity_keys.values())))
        
        return BatchFeatureVectorResponse(
            features=result.get("features", {}),
            feature_service=request.feature_service,
            entity_count=entity_count,
            retrieved_at=datetime.now().isoformat(),
            latency_ms=latency,
            source="online",
        )
        
    except Exception as e:
        logger.error(f"Batch feature retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/feature-store/feature-views")
async def list_feature_views():
    """List all feature views."""
    if not feature_store:
        raise HTTPException(status_code=503, detail="Feature store not available")
    
    views = []
    for fv in feature_store.list_feature_views():
        views.append({
            "name": fv.name,
            "entities": fv.entities,
            "features": fv.get_feature_names(),
            "online": fv.online,
            "ttl_seconds": int(fv.ttl.total_seconds()) if fv.ttl else None,
            "source": fv.source,
            "tags": fv.tags,
            "owner": fv.owner,
        })
    
    return {"feature_views": views}


@app.get("/feature-store/feature-services")
async def list_feature_services():
    """List all feature services."""
    if not feature_store:
        raise HTTPException(status_code=503, detail="Feature store not available")
    
    services = []
    for fs in feature_store.list_feature_services():
        services.append({
            "name": fs.name,
            "feature_views": fs.feature_views,
            "description": fs.description,
            "tags": fs.tags,
            "owner": fs.owner,
        })
    
    return {"feature_services": services}


@app.get("/feature-store/feature-views/{view_name}/stats")
async def get_feature_view_stats(view_name: str):
    """Get statistics for a feature view."""
    if not feature_store:
        raise HTTPException(status_code=503, detail="Feature store not available")
    
    offline_stats = feature_store.get_offline_stats(view_name)
    online_stats = await feature_store.get_online_stats(view_name)
    
    return {
        "feature_view": view_name,
        "offline": offline_stats,
        "online": online_stats,
    }


@app.post("/feature-store/materialize/{view_name}")
async def materialize_feature_view(
    view_name: str,
    mode: str = Query("incremental", enum=["full", "incremental"]),
    background_tasks: BackgroundTasks = None,
):
    """Trigger materialization for a feature view."""
    if not feature_store or not feature_store.materialization_engine:
        raise HTTPException(status_code=503, detail="Materialization engine not available")
    
    from energy_forecasting.feature_store.materialization import MaterializationMode
    
    materialization_mode = MaterializationMode.FULL if mode == "full" else MaterializationMode.INCREMENTAL
    
    # Run in background
    if background_tasks:
        background_tasks.add_task(
            feature_store.materialize,
            feature_view_name=view_name,
            mode=materialization_mode,
            triggered_by="api",
        )
        return {"status": "started", "feature_view": view_name, "mode": mode}
    else:
        job = await feature_store.materialize(
            feature_view_name=view_name,
            mode=materialization_mode,
            triggered_by="api",
        )
        return {
            "status": job.status.value,
            "feature_view": view_name,
            "mode": mode,
            "rows_processed": job.rows_processed,
            "latency_ms": (job.end_time - job.start_time).total_seconds() * 1000 if job.end_time else 0,
        }


# ==================== Enhanced Prediction Endpoints ====================

class EnhancedPredictionRequest(PredictionRequest):
    """Enhanced prediction request with feature store integration."""
    use_feature_store: bool = Field(True, description="Whether to enrich features from feature store")
    feature_service: str = Field("energy_forecasting_v1", description="Feature service to use for enrichment")
    entity_key: Optional[Dict[str, Any]] = Field(None, description="Entity key for feature store lookup")


@app.post("/predict/enhanced", response_model=PredictionResponse)
async def predict_enhanced(request: EnhancedPredictionRequest):
    """
    Enhanced prediction with automatic feature enrichment from feature store.
    """
    model = get_model(request.model)
    
    start_time = datetime.now()
    
    try:
        # Prepare base input
        if request.features:
            base_features = request.features
        elif request.series:
            # Use last row of series as base features
            df = pd.DataFrame(request.series)
            base_features = df.iloc[-1].to_dict()
        else:
            raise HTTPException(status_code=400, detail="Either features or series must be provided")
        
        # Enrich with feature store if enabled
        if request.use_feature_store and feature_store_mixin and request.entity_key:
            logger.debug(f"Enriching features from feature store for {request.entity_key}")
            enriched_features = await feature_store_mixin.enrich_prediction_request(
                request_features=base_features,
                entity_key=request.entity_key,
                feature_service=request.feature_service,
            )
        else:
            enriched_features = base_features
        
        # Convert to DataFrame
        X = pd.DataFrame([enriched_features])
        
        # Predict
        horizon = request.horizon or model.horizon
        predictions = model.predict(X, horizon=horizon)
        
        # Intervals if requested
        lower = None
        upper = None
        if request.include_intervals:
            pred, lower_arr, upper_arr = model.predict_with_interval(
                X, horizon=horizon, alpha=request.alpha or 0.05
            )
            predictions = pred
            lower = lower_arr.tolist() if hasattr(lower_arr, 'tolist') else lower_arr
            upper = upper_arr.tolist() if hasattr(upper_arr, 'tolist') else upper_arr
        
        latency = (datetime.now() - start_time).total_seconds()
        
        # Record metrics
        PREDICTION_COUNTER.labels(model=request.model or 'default', status='success').inc()
        PREDICTION_LATENCY.labels(model=request.model or 'default').observe(latency)
        
        return PredictionResponse(
            predictions=predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            lower_bound=lower,
            upper_bound=upper,
            horizon=horizon,
            model=request.model or 'default',
            latency_ms=latency * 1000,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        PREDICTION_COUNTER.labels(model=request.model or 'default', status='error').inc()
        logger.error(f"Enhanced prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Existing Endpoints ====================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        models_loaded=len(model_registry),
        models=list(model_registry.keys())
    )


@app.get("/metrics", response_class=Response)
async def prometheus_metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type="text/plain"
    )


@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """List loaded models."""
    return [
        ModelInfo(
            name=name,
            horizon=meta.get('horizon'),
            prediction_length=meta.get('prediction_length'),
            fitted=meta.get('fitted', False),
            fitted_at=meta.get('fitted_at'),
            training_metrics=meta.get('training_metrics', {})
        )
        for name, meta in model_metadata.items()
    ]


@app.post("/models/load/{model_name}")
async def load_model(model_name: str, background_tasks: BackgroundTasks):
    """Load a model into memory."""
    if model_name in model_registry:
        return {"status": "already_loaded", "model": model_name}
    
    registry_path = get_config().serving.get('model_registry', 'models/registry')
    model_path = os.path.join(registry_path, f"{model_name}.joblib")
    
    if not os.path.exists(model_path):
        alt_paths = [
            f"models/checkpoints/{model_name}.joblib",
            f"{model_name}.joblib",
        ]
        for p in alt_paths:
            if os.path.exists(p):
                model_path = p
                break
        else:
            raise HTTPException(status_code=404, detail=f"Model file not found: {model_path}")
    
    try:
        import joblib
        start_time = datetime.now()
        model = joblib.load(model_path)
        load_time = (datetime.now() - start_time).total_seconds()
        
        if isinstance(model, dict) and 'model_state' in model:
            raise HTTPException(
                status_code=500, 
                detail="Model state dict loading not fully implemented. Load model class directly."
            )
        
        model_registry[model_name] = model
        model_metadata[model_name] = {
            'loaded_at': datetime.now().isoformat(),
            'load_time_seconds': load_time,
            'source_path': model_path,
        }
        
        if hasattr(model, 'horizon'):
            model_metadata[model_name]['horizon'] = model.horizon
        if hasattr(model, 'prediction_length'):
            model_metadata[model_name]['prediction_length'] = model.prediction_length
        if hasattr(model, 'is_fitted'):
            model_metadata[model_name]['fitted'] = model.is_fitted
        if hasattr(model, 'fitted_at'):
            model_metadata[model_name]['fitted_at'] = model.fitted_at.isoformat() if model.fitted_at else None
        
        MODEL_LOAD_TIME.labels(model=model_name).observe(load_time)
        ACTIVE_MODELS.inc()
        
        logger.info(f"Loaded model {model_name} in {load_time:.2f}s")
        
        return {"status": "loaded", "model": model_name, "load_time": load_time}
        
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/unload/{model_name}")
async def unload_model(model_name: str):
    """Unload a model from memory."""
    if model_name not in model_registry:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not loaded")
    
    del model_registry[model_name]
    del model_metadata[model_name]
    ACTIVE_MODELS.dec()
    
    return {"status": "unloaded", "model": model_name}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Single prediction endpoint."""
    model = get_model(request.model)
    
    start_time = datetime.now()
    
    try:
        if request.features:
            X = pd.DataFrame([request.features])
        elif request.series:
            X = pd.DataFrame(request.series)
        else:
            raise HTTPException(status_code=400, detail="Either features or series must be provided")
        
        horizon = request.horizon or model.horizon
        predictions = model.predict(X, horizon=horizon)
        
        lower = None
        upper = None
        if request.include_intervals:
            pred, lower_arr, upper_arr = model.predict_with_interval(
                X, horizon=horizon, alpha=request.alpha or 0.05
            )
            predictions = pred
            lower = lower_arr.tolist() if hasattr(lower_arr, 'tolist') else lower_arr
            upper = upper_arr.tolist() if hasattr(upper_arr, 'tolist') else upper_arr
        
        latency = (datetime.now() - start_time).total_seconds()
        
        PREDICTION_COUNTER.labels(model=request.model or 'default', status='success').inc()
        PREDICTION_LATENCY.labels(model=request.model or 'default').observe(latency)
        
        return PredictionResponse(
            predictions=predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            lower_bound=lower,
            upper_bound=upper,
            horizon=horizon,
            model=request.model or 'default',
            latency_ms=latency * 1000,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        PREDICTION_COUNTER.labels(model=request.model or 'default', status='error').inc()
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction endpoint."""
    model = get_model(request.model)
    
    start_time = datetime.now()
    
    try:
        if isinstance(request.inputs, list):
            X = pd.DataFrame(request.inputs)
        else:
            X = request.inputs
        
        horizon = request.horizon or model.horizon
        
        if len(X) == 1:
            predictions = model.predict(X, horizon=horizon)
            predictions = [predictions]
        else:
            predictions = model.predict(X, horizon=horizon)
        
        intervals = None
        if request.include_intervals:
            pred, lower, upper = model.predict_with_interval(
                X, horizon=horizon, alpha=request.alpha or 0.05
            )
            predictions = pred
            intervals = {
                'lower': lower.tolist() if hasattr(lower, 'tolist') else lower,
                'upper': upper.tolist() if hasattr(upper, 'tolist') else upper,
            }
        
        latency = (datetime.now() - start_time).total_seconds()
        
        PREDICTION_COUNTER.labels(model=request.model or 'default', status='success').inc()
        PREDICTION_LATENCY.labels(model=request.model or 'default').observe(latency)
        
        return BatchPredictionResponse(
            predictions=predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            intervals=intervals,
            horizon=horizon,
            model=request.model or 'default',
            latency_ms=latency * 1000,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        PREDICTION_COUNTER.labels(model=request.model or 'default', status='error').inc()
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/forecast", response_model=PredictionResponse)
async def forecast(request: PredictionRequest):
    """Direct forecast endpoint (uses model's forecast method)."""
    model = get_model(request.model)
    
    start_time = datetime.now()
    
    try:
        if not request.series:
            raise HTTPException(status_code=400, detail="Series required for forecast")
        
        X = pd.DataFrame(request.series)
        horizon = request.horizon or model.horizon
        
        if hasattr(model, 'forecast'):
            predictions = model.forecast(horizon, X_future=X)
        else:
            predictions = model.predict(X, horizon=horizon)
        
        lower = None
        upper = None
        if request.include_intervals:
            pred, lower_arr, upper_arr = model.predict_with_interval(
                X, horizon=horizon, alpha=request.alpha or 0.05
            )
            predictions = pred
            lower = lower_arr.tolist() if hasattr(lower_arr, 'tolist') else lower_arr
            upper = upper_arr.tolist() if hasattr(upper_arr, 'tolist') else upper_arr
        
        latency = (datetime.now() - start_time).total_seconds()
        
        return PredictionResponse(
            predictions=predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            lower_bound=lower,
            upper_bound=upper,
            horizon=horizon,
            model=request.model or 'default',
            latency_ms=latency * 1000,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Forecast failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/{model_name}/info")
async def model_info(model_name: str):
    """Get detailed model information."""
    if model_name not in model_registry:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not loaded")
    
    model = model_registry[model_name]
    meta = model_metadata.get(model_name, {})
    
    info = {
        'name': model_name,
        'type': type(model).__name__,
        'horizon': getattr(model, 'horizon', None),
        'prediction_length': getattr(model, 'prediction_length', None),
        'fitted': getattr(model, 'is_fitted', None),
        'fitted_at': getattr(model, 'fitted_at', None),
        'params': getattr(model, 'get_params', lambda: {})(),
        'feature_names': getattr(model, 'feature_names', None),
        'training_history': getattr(model, 'training_history', None),
    }
    
    info.update(meta)
    
    return info


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )


# Run with: uvicorn energy_forecasting.serving.api:app --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)