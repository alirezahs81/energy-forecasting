"""
Unit tests for API schemas and utilities.
"""
import pytest
from pydantic import ValidationError

from energy_forecasting.serving.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfo,
    HealthResponse,
)


class TestPredictionRequest:
    """Test PredictionRequest schema."""
    
    def test_valid_features_request(self):
        """Test valid request with features."""
        request = PredictionRequest(
            model="ensemble",
            features={
                "hour": 14,
                "day_of_week": 2,
                "temp_celsius": 22.5,
            },
            horizon=24,
            include_intervals=True,
            alpha=0.05
        )
        assert request.model == "ensemble"
        assert request.horizon == 24
        assert request.include_intervals is True
    
    def test_valid_series_request(self):
        """Test valid request with series."""
        request = PredictionRequest(
            model="lightgbm",
            series=[
                {"timestamp": "2024-01-15T10:00:00", "Global_active_power": 2.3},
                {"timestamp": "2024-01-15T11:00:00", "Global_active_power": 2.5},
            ],
            horizon=24
        )
        assert len(request.series) == 2
    
    def test_invalid_no_input(self):
        """Test request fails without features or series."""
        with pytest.raises(ValidationError) as exc:
            PredictionRequest(model="test")
        assert "Either 'features' or 'series' must be provided" in str(exc.value)
    
    def test_invalid_horizon(self):
        """Test invalid horizon values."""
        with pytest.raises(ValidationError):
            PredictionRequest(features={"a": 1}, horizon=0)
        with pytest.raises(ValidationError):
            PredictionRequest(features={"a": 1}, horizon=10000)
    
    def test_invalid_alpha(self):
        """Test invalid alpha values."""
        with pytest.raises(ValidationError):
            PredictionRequest(features={"a": 1}, alpha=0.0)
        with pytest.raises(ValidationError):
            PredictionRequest(features={"a": 1}, alpha=1.0)


class TestBatchPredictionRequest:
    """Test BatchPredictionRequest schema."""
    
    def test_valid_batch(self):
        """Test valid batch request."""
        request = BatchPredictionRequest(
            model="ensemble",
            inputs=[
                {"hour": 14, "temp_celsius": 22.5},
                {"hour": 15, "temp_celsius": 23.0},
            ],
            horizon=24
        )
        assert len(request.inputs) == 2
    
    def test_empty_batch(self):
        """Test empty batch fails."""
        with pytest.raises(ValidationError):
            BatchPredictionRequest(model="test", inputs=[])


class TestModelInfo:
    """Test ModelInfo schema."""
    
    def test_model_info(self):
        """Test ModelInfo creation."""
        info = ModelInfo(
            name="lightgbm",
            horizon=24,
            prediction_length=24,
            fitted=True,
            fitted_at="2024-01-15T10:00:00",
            training_metrics={"mae": 0.45, "rmse": 0.60}
        )
        assert info.name == "lightgbm"
        assert info.fitted is True


class TestHealthResponse:
    """Test HealthResponse schema."""
    
    def test_health_response(self):
        """Test HealthResponse creation."""
        health = HealthResponse(
            status="healthy",
            timestamp="2024-01-15T10:00:00",
            models_loaded=3,
            models=["lightgbm", "xgboost", "catboost"]
        )
        assert health.status == "healthy"
        assert health.models_loaded == 3


class TestPredictionResponse:
    """Test PredictionResponse schema."""
    
    def test_prediction_response(self):
        """Test PredictionResponse creation."""
        response = PredictionResponse(
            predictions=[1.0, 2.0, 3.0],
            lower_bound=[0.5, 1.5, 2.5],
            upper_bound=[1.5, 2.5, 3.5],
            horizon=24,
            model="ensemble",
            latency_ms=15.5,
            timestamp="2024-01-15T10:00:00"
        )
        assert len(response.predictions) == 3
        assert response.lower_bound is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])