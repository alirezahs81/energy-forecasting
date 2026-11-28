"""
Unit tests for model base classes and utilities.
"""
import numpy as np
import pandas as pd
import pytest
import tempfile
import os

from energy_forecasting.models.base import BaseForecaster, MultiHorizonForecaster


class DummyModel(BaseForecaster):
    """Dummy model for testing base class."""
    
    def __init__(self, name="dummy", bias=0.0, **kwargs):
        super().__init__(name=name, **kwargs)
        self.bias = bias
        self.fitted_value = None
    
    def fit(self, X, y, X_val=None, y_val=None, **kwargs):
        self.fitted_value = np.mean(y) if hasattr(y, '__len__') else y
        self.is_fitted = True
        return self
    
    def predict(self, X, horizon=None, **kwargs):
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        n = len(X) if hasattr(X, '__len__') else 1
        h = horizon or self.horizon
        return np.full((n, h) if n > 1 else h, self.fitted_value + self.bias)
    
    def predict_with_interval(self, X, horizon=None, alpha=0.05, **kwargs):
        pred = self.predict(X, horizon)
        return pred, pred - 1, pred + 1
    
    def _get_model_state(self):
        return {'bias': self.bias, 'fitted_value': self.fitted_value}
    
    def _set_model_state(self, state):
        self.bias = state['bias']
        self.fitted_value = state['fitted_value']


class TestBaseForecaster:
    """Test BaseForecaster abstract class."""
    
    def test_init(self):
        """Test initialization."""
        model = DummyModel(name="test", horizon=24, prediction_length=24)
        assert model.name == "test"
        assert model.horizon == 24
        assert model.prediction_length == 24
        assert not model.is_fitted
        assert model.training_history == {}
    
    def test_fit_predict(self):
        """Test fit and predict."""
        model = DummyModel(name="test", horizon=3)
        X = np.random.randn(100, 5)
        y = np.ones(100) * 5.0
        
        model.fit(X, y)
        assert model.is_fitted
        assert model.fitted_value == 5.0
        
        pred = model.predict(X[:5], horizon=3)
        assert pred.shape == (5, 3)
        assert np.allclose(pred, 5.0)
    
    def test_predict_not_fitted(self):
        """Test predict raises error when not fitted."""
        model = DummyModel()
        X = np.random.randn(10, 5)
        with pytest.raises(ValueError, match="not fitted"):
            model.predict(X)
    
    def test_get_set_params(self):
        """Test get/set params."""
        model = DummyModel(name="test", horizon=24, bias=1.5)
        params = model.get_params()
        assert params['name'] == "test"
        assert params['horizon'] == 24
        assert params['bias'] == 1.5
        
        model.set_params(bias=2.5, horizon=48)
        assert model.bias == 2.5
        assert model.horizon == 48
    
    def test_save_load(self):
        """Test model serialization."""
        model = DummyModel(name="test_save", horizon=6, bias=2.0)
        X = np.random.randn(50, 3)
        y = np.ones(50) * 10.0
        model.fit(X, y)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.joblib")
            model.save(path)
            
            # Load
            loaded = DummyModel.load(path)
            assert loaded.name == "test_save"
            assert loaded.horizon == 6
            assert loaded.bias == 2.0
            assert loaded.fitted_value == 10.0
            assert loaded.is_fitted
            
            # Predictions should match
            orig_pred = model.predict(X[:5])
            loaded_pred = loaded.predict(X[:5])
            np.testing.assert_array_almost_equal(orig_pred, loaded_pred)
    
    def test_repr(self):
        """Test string representation."""
        model = DummyModel(name="test_repr", horizon=12)
        repr_str = repr(model)
        assert "DummyModel" in repr_str
        assert "test_repr" in repr_str
        assert "horizon=12" in repr_str
        assert "fitted=False" in repr_str


class TestMultiHorizonForecaster:
    """Test MultiHorizonForecaster base class."""
    
    class DummyMulti(MultiHorizonForecaster):
        def __init__(self, **kwargs):
            super().__init__(name="multi_dummy", horizons=[1, 6, 24], **kwargs)
            self.models = {}
        
        def fit_horizon(self, horizon, X, y, X_val=None, y_val=None, **kwargs):
            model = DummyModel(name=f"h{horizon}", horizon=horizon, bias=horizon * 0.1)
            model.fit(X, y)
            return model
        
        def _create_horizon_model(self, horizon):
            return DummyModel(name=f"h{horizon}", horizon=horizon)
    
    def test_multi_horizon_fit(self):
        """Test multi-horizon fitting."""
        model = self.DummyMulti()
        X = np.random.randn(100, 5)
        y = np.ones(100) * 5.0
        
        model.fit(X, y)
        assert model.is_fitted
        assert len(model.models) == 3
        assert 1 in model.models
        assert 6 in model.models
        assert 24 in model.models
    
    def test_multi_horizon_predict(self):
        """Test multi-horizon prediction."""
        model = self.DummyMulti()
        X = np.random.randn(100, 5)
        y = np.ones(100) * 5.0
        model.fit(X, y)
        
        # Predict specific horizon
        pred_6 = model.predict(X[:5], horizon=6)
        assert pred_6.shape == (5, 6)
        # Bias should be 6 * 0.1 = 0.6, so pred = 5.0 + 0.6 = 5.6
        assert np.allclose(pred_6, 5.6)
        
        # Predict all horizons
        all_preds = model.predict_all_horizons(X[:5])
        assert len(all_preds) == 3
        assert 1 in all_preds
        assert 6 in all_preds
        assert 24 in all_preds


if __name__ == "__main__":
    pytest.main([__file__, "-v"])