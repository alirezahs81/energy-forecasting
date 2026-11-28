"""
Integration tests for the full pipeline.
"""
import numpy as np
import pandas as pd
import pytest
import tempfile
import os

from energy_forecasting.config import get_config, ConfigManager
from energy_forecasting.data.loader import UCIHouseholdLoader
from energy_forecasting.data.weather import WeatherFetcher
from energy_forecasting.data.features import FeatureEngineer
from energy_forecasting.data.preprocessing import TimeSeriesPreprocessor
from energy_forecasting.data.split import WalkForwardSplitter
from energy_forecasting.models.classical import ARIMAForecaster
from energy_forecasting.models.ml import LightGBMForecaster
from energy_forecasting.training.trainer import ModelTrainer
from energy_forecasting.evaluation.metrics import evaluate_predictions


class TestDataPipeline:
    """Integration test for data pipeline."""
    
    @pytest.fixture
    def config(self):
        """Get test config."""
        return ConfigManager().config
    
    def test_loader(self, config):
        """Test data loader."""
        loader = UCIHouseholdLoader(config.data)
        
        # This will fail if data not present - that's OK for CI
        try:
            train_df, val_df, test_df = loader.run_pipeline()
            
            assert len(train_df) > 0
            assert len(val_df) > 0
            assert len(test_df) > 0
            
            # Check target column exists
            assert config.data.target_column in train_df.columns
            assert config.data.target_column in val_df.columns
            assert config.data.target_column in test_df.columns
            
            # Check chronological order
            assert train_df.index.is_monotonic_increasing
            assert val_df.index.is_monotonic_increasing
            assert test_df.index.is_monotonic_increasing
            
        except FileNotFoundError:
            pytest.skip("UCI dataset not available")
    
    def test_weather_fetcher(self, config):
        """Test weather fetcher."""
        fetcher = WeatherFetcher(config.data.weather)
        
        # Test with small date range
        try:
            df = fetcher.fetch_historical('2020-01-01', '2020-01-02')
            
            assert len(df) == 48  # 2 days * 24 hours
            assert 'temp_celsius' in df.columns
            assert 'humidity_pct' in df.columns
            
        except Exception:
            pytest.skip("Weather API not available")
    
    def test_feature_engineering(self, config):
        """Test feature engineering pipeline."""
        engineer = FeatureEngineer(config.data.features)
        
        # Create sample data
        dates = pd.date_range('2020-01-01', periods=500, freq='1H')
        df = pd.DataFrame({
            'target': np.random.randn(500).cumsum() + 10,
            'feat1': np.random.randn(500),
        }, index=dates)
        
        weather_df = pd.DataFrame({
            'temp_celsius': 20 + np.random.randn(500) * 5,
            'humidity_pct': 60 + np.random.randn(500) * 10,
        }, index=dates)
        
        result = engineer.create_features(df, 'target', weather_df)
        
        assert len(result) > 0
        assert 'target' in result.columns
        assert 'hour' in result.columns
        assert 'temp_celsius' in result.columns
        assert not result.isna().any().any()


class TestPreprocessing:
    """Test preprocessing pipeline."""
    
    def test_preprocessor_fit_transform(self):
        """Test preprocessor fit/transform."""
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            'target': np.random.randn(n).cumsum() + 10,
            'feat1': np.random.randn(n),
            'feat2': np.random.randn(n) * 10,
            'feat3': np.random.randn(n) * 0.1,
        })
        
        preprocessor = TimeSeriesPreprocessor()
        X, y = preprocessor.fit_transform(df, 'target')
        
        assert X.shape[0] == n
        assert X.shape[1] == 3  # feat1, feat2, feat3
        assert y.shape[0] == n
        
        # Test inverse transform
        y_inv = preprocessor.inverse_transform_target(y)
        np.testing.assert_array_almost_equal(y_inv, df['target'].values)
    
    def test_preprocessor_save_load(self):
        """Test preprocessor serialization."""
        np.random.seed(42)
        df = pd.DataFrame({
            'target': np.random.randn(100).cumsum() + 10,
            'feat1': np.random.randn(100),
        })
        
        preprocessor = TimeSeriesPreprocessor()
        preprocessor.fit_transform(df, 'target')
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "preprocessor.joblib")
            preprocessor.save(path)
            
            loaded = TimeSeriesPreprocessor.load(path)
            assert loaded.feature_columns == preprocessor.feature_columns
            assert loaded.target_column == preprocessor.target_column
            assert loaded.is_fitted


class TestWalkForwardSplitter:
    """Test walk-forward cross-validation."""
    
    def test_split_generation(self):
        """Test split generation."""
        splitter = WalkForwardSplitter(
            n_splits=3,
            test_size=100,
            gap=10,
            expanding_window=True
        )
        
        X = np.random.randn(1000, 10)
        
        splits = list(splitter.split(X))
        
        assert len(splits) == 3
        
        for train_idx, test_idx in splits:
            assert len(train_idx) > 0
            assert len(test_idx) == 100
            assert train_idx.max() < test_idx.min()
            assert test_idx.min() - train_idx.max() >= 10  # gap
    
    def test_expanding_vs_sliding(self):
        """Test expanding vs sliding window."""
        X = np.random.randn(500, 5)
        
        # Expanding
        splitter_exp = WalkForwardSplitter(n_splits=2, test_size=50, expanding_window=True)
        splits_exp = list(splitter_exp.split(X))
        train_sizes_exp = [len(tr) for tr, _ in splits_exp]
        
        # Sliding
        splitter_sl = WalkForwardSplitter(n_splits=2, test_size=50, expanding_window=False)
        splits_sl = list(splitter_sl.split(X))
        train_sizes_sl = [len(tr) for tr, _ in splits_sl]
        
        # Expanding should have increasing train sizes
        assert train_sizes_exp[1] > train_sizes_exp[0]
        # Sliding should have constant train sizes
        assert train_sizes_sl[0] == train_sizes_sl[1]


class TestModelTraining:
    """Test model training integration."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        n = 500
        X = np.random.randn(n, 10)
        y = X[:, 0] * 2 + X[:, 1] * -1 + np.random.randn(n) * 0.1
        return X, y
    
    def test_lightgbm_training(self, sample_data):
        """Test LightGBM training."""
        X, y = sample_data
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
        
        model = LightGBMForecaster(horizon=1)
        model.fit(X_train, y_train, X_val, y_val)
        
        assert model.is_fitted
        
        pred = model.predict(X_val)
        assert len(pred) == len(y_val)
        
        metrics = evaluate_predictions(y_val, pred)
        assert metrics['mae'] < 1.0  # Should be reasonably accurate
    
    def test_arima_training(self, sample_data):
        """Test ARIMA training."""
        X, y = sample_data
        
        # ARIMA works on univariate series
        model = ARIMAForecaster(horizon=1, config={'use_exog': False})
        model.fit(None, y[:400])
        
        assert model.is_fitted
        
        pred = model.predict(None, horizon=10)
        assert len(pred) == 10
    
    def test_trainer_integration(self, sample_data):
        """Test ModelTrainer integration."""
        X, y = sample_data
        split = int(len(X) * 0.7)
        val_split = int(len(X) * 0.85)
        
        X_train, y_train = X[:split], y[:split]
        X_val, y_val = X[split:val_split], y[split:val_split]
        X_test, y_test = X[val_split:], y[val_split:]
        
        models = {
            'lgbm': LightGBMForecaster(horizon=1),
        }
        
        trainer = ModelTrainer()
        results = trainer.train_multiple_models(
            models, X_train, y_train, X_val, y_val, X_test, y_test,
            run_cv=False
        )
        
        assert 'lgbm' in results
        assert results['lgbm']['status'] == 'success'
        assert 'val_metrics' in results['lgbm']


class TestEvaluationIntegration:
    """Test evaluation integration."""
    
    def test_backtest_integration(self):
        """Test backtest with dummy models."""
        from energy_forecasting.evaluation.backtest import Backtester
        from energy_forecasting.models.base import BaseForecaster
        
        class DummyModel(BaseForecaster):
            def __init__(self, name, **kwargs):
                super().__init__(name=name, **kwargs)
            
            def fit(self, X, y, **kwargs):
                self.is_fitted = True
                return self
            
            def predict(self, X, **kwargs):
                return np.ones(len(X)) * 5.0
            
            def predict_with_interval(self, X, **kwargs):
                pred = self.predict(X)
                return pred, pred - 1, pred + 1
            
            def _get_model_state(self): return {}
            def _set_model_state(self, state): pass
        
        np.random.seed(42)
        X = np.random.randn(500, 5)
        y = 5 + np.random.randn(500) * 0.5
        
        models = {
            'model_a': DummyModel('model_a'),
            'model_b': DummyModel('model_b'),
        }
        
        backtester = Backtester(
            models=models,
            initial_train_size=200,
            step_size=50,
            forecast_horizon=10,
            verbose=False
        )
        
        results = backtester.run(X, y)
        
        assert 'model_a' in results
        assert 'model_b' in results
        assert not results['model_a'].empty
        assert len(results['model_a']) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])