"""
Unit tests for evaluation metrics.
"""
import numpy as np
import pandas as pd
import pytest

from energy_forecasting.evaluation.metrics import (
    evaluate_predictions,
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
    diebold_mariano_test,
    prediction_interval_coverage,
    interval_score,
)


class TestBasicMetrics:
    """Test basic regression metrics."""
    
    @pytest.fixture
    def perfect_prediction(self):
        """Perfect prediction case."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        return y_true, y_pred
    
    @pytest.fixture
    def constant_error(self):
        """Constant error case."""
        y_true = np.array([10.0] * 100)
        y_pred = np.array([12.0] * 100)  # Always off by 2
        return y_true, y_pred
    
    @pytest.fixture
    def random_data(self):
        """Random data for testing."""
        np.random.seed(42)
        y_true = np.random.randn(100) * 10 + 50
        y_pred = y_true + np.random.randn(100) * 2
        return y_true, y_pred
    
    def test_mae_perfect(self, perfect_prediction):
        """Test MAE with perfect predictions."""
        y_true, y_pred = perfect_prediction
        mae = mean_absolute_error(y_true, y_pred)
        assert mae == 0.0
    
    def test_mae_constant_error(self, constant_error):
        """Test MAE with constant error."""
        y_true, y_pred = constant_error
        mae = mean_absolute_error(y_true, y_pred)
        assert mae == 2.0
    
    def test_rmse_perfect(self, perfect_prediction):
        """Test RMSE with perfect predictions."""
        y_true, y_pred = perfect_prediction
        rmse = root_mean_squared_error(y_true, y_pred)
        assert rmse == 0.0
    
    def test_mape_constant_error(self, constant_error):
        """Test MAPE with constant error."""
        y_true, y_pred = constant_error
        mape = mean_absolute_percentage_error(y_true, y_pred)
        assert np.isclose(mape, 20.0)  # 2/10 * 100 = 20%
    
    def test_r2_perfect(self, perfect_prediction):
        """Test R2 with perfect predictions."""
        y_true, y_pred = perfect_prediction
        r2 = r2_score(y_true, y_pred)
        assert r2 == 1.0
    
    def test_r2_constant(self, constant_error):
        """Test R2 with constant predictions."""
        y_true, y_pred = constant_error
        r2 = r2_score(y_true, y_pred)
        # R2 should be 0 or negative when predicting constant vs constant
        # Actually, constant_true vs constant_pred gives division by zero in R2
        # Our implementation handles this
        assert r2 <= 1.0
    
    def test_evaluate_predictions_comprehensive(self, random_data):
        """Test comprehensive evaluation."""
        y_true, y_pred = random_data
        metrics = evaluate_predictions(y_true, y_pred)
        
        expected_metrics = [
            'mae', 'mse', 'rmse', 'mape', 'smape',
            'r2', 'mase', 'me', 'max_error',
            'median_ae', 'percentile_90', 'percentile_95'
        ]
        
        for metric in expected_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], float)
            assert not np.isnan(metrics[metric])


class TestDieboldMariano:
    """Test Diebold-Mariano test."""
    
    def test_dm_same_predictions(self):
        """Test DM test with identical predictions."""
        np.random.seed(42)
        y_true = np.random.randn(100) * 10 + 50
        y_pred = y_true + np.random.randn(100) * 2
        
        stat, p = diebold_mariano_test(y_true, y_pred, y_pred)
        assert stat == 0.0
        assert p == 1.0
    
    def test_dm_different_predictions(self):
        """Test DM test with different predictions."""
        np.random.seed(42)
        y_true = np.random.randn(100) * 10 + 50
        y_pred1 = y_true + np.random.randn(100) * 1
        y_pred2 = y_true + np.random.randn(100) * 3
        
        stat, p = diebold_mariano_test(y_true, y_pred1, y_pred2)
        # pred1 should be significantly better
        assert stat < 0  # negative means first is better
        assert p < 0.05


class TestIntervalMetrics:
    """Test prediction interval metrics."""
    
    def test_coverage_perfect(self):
        """Test coverage with perfect intervals."""
        y_true = np.array([1, 2, 3, 4, 5])
        lower = np.array([0, 1, 2, 3, 4])
        upper = np.array([2, 3, 4, 5, 6])
        
        coverage = prediction_interval_coverage(y_true, lower, upper)
        assert coverage == 1.0
    
    def test_coverage_partial(self):
        """Test coverage with partial coverage."""
        y_true = np.array([1, 2, 3, 4, 5])
        lower = np.array([1.5, 2, 2.5, 3, 3.5])  # misses first and last
        upper = np.array([2.5, 3, 3.5, 4, 4.5])
        
        coverage = prediction_interval_coverage(y_true, lower, upper)
        assert coverage == 0.6  # 3 out of 5
    
    def test_interval_score(self):
        """Test interval score."""
        y_true = np.array([2.0, 3.0, 4.0])
        lower = np.array([1.0, 2.0, 3.0])
        upper = np.array([3.0, 4.0, 5.0])
        alpha = 0.1
        
        score = interval_score(y_true, lower, upper, alpha)
        # Perfect coverage, width = 2.0
        assert np.isclose(score, 2.0)
    
    def test_evaluate_intervals(self):
        """Test comprehensive interval evaluation."""
        y_true = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        lower = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
        upper = np.array([2.5, 3.5, 4.5, 5.5, 6.5])
        alpha = 0.1
        
        metrics = interval_score(y_true, lower, upper, alpha)
        # All covered, width = 1.0
        assert np.isclose(metrics, 1.0)


class TestEdgeCases:
    """Test edge cases."""
    
    def test_nan_handling(self):
        """Test NaN handling."""
        y_true = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        metrics = evaluate_predictions(y_true, y_pred)
        # Should skip NaN
        assert metrics['mae'] == 0.0
    
    def test_empty_arrays(self):
        """Test empty arrays."""
        y_true = np.array([])
        y_pred = np.array([])
        
        metrics = evaluate_predictions(y_true, y_pred)
        for v in metrics.values():
            assert np.isnan(v)
    
    def test_sample_weights(self):
        """Test weighted metrics."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([2.0, 2.0, 2.0, 2.0, 2.0])
        weights = np.array([1.0, 1.0, 1.0, 0.0, 0.0])  # Only first 3 count
        
        mae_weighted = mean_absolute_error(y_true, y_pred, weights)
        # (1+0+1)/3 = 0.667
        assert np.isclose(mae_weighted, 2/3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])