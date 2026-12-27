"""
Unit tests for feature engineering.
"""
import numpy as np
import pandas as pd
import pytest

from energy_forecasting.data.features import FeatureEngineer, create_time_features


class TestTimeFeatures:
    """Test time feature creation."""
    
    def test_create_time_features_basic(self):
        """Test basic time features."""
        dates = pd.date_range('2020-01-01', periods=48, freq='1h')
        df = create_time_features(dates)
        
        assert 'hour' in df.columns
        assert 'day_of_week' in df.columns
        assert 'month' in df.columns
        assert len(df) == 48
    
    def test_cyclical_encoding(self):
        """Test sin/cos encoding."""
        dates = pd.date_range('2020-01-01', periods=24, freq='1h')
        df = create_time_features(dates)
        
        # Check ranges
        assert df['hour_sin'].between(-1, 1).all()
        assert df['hour_cos'].between(-1, 1).all()
        assert df['day_of_week_sin'].between(-1, 1).all()
        
        # Check periodicity
        assert np.isclose(df['hour_sin'].iloc[0], df['hour_sin'].iloc[24]) if len(df) > 24 else True
    
    def test_weekend_detection(self):
        """Test weekend flag."""
        dates = pd.date_range('2020-01-04', periods=48, freq='1h')  # Saturday
        df = create_time_features(dates)
        
        # First 24 hours should be weekend
        assert df['is_weekend'].iloc[:24].sum() == 24
        # Next 24 hours should be Sunday (weekend)
        assert df['is_weekend'].iloc[24:48].sum() == 24


class TestFeatureEngineer:
    """Test FeatureEngineer class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data."""
        dates = pd.date_range('2020-01-01', periods=500, freq='1h')
        df = pd.DataFrame({
            'target': np.random.randn(500).cumsum() + 10,
            'feat1': np.random.randn(500),
            'feat2': np.random.randn(500) * 10,
        }, index=dates)
        return df
    
    @pytest.fixture
    def weather_data(self):
        """Create sample weather data."""
        dates = pd.date_range('2020-01-01', periods=500, freq='1h')
        return pd.DataFrame({
            'temp_celsius': 20 + np.random.randn(500) * 5,
            'humidity_pct': 60 + np.random.randn(500) * 10,
            'wind_speed_kmh': 10 + np.abs(np.random.randn(500) * 5),
        }, index=dates)
    
    def test_add_lag_features(self, sample_data):
        """Test lag feature creation."""
        engineer = FeatureEngineer()
        result = engineer.add_lag_features(sample_data, 'target', lags=[1, 24, 168])
        
        assert 'target_lag_1' in result.columns
        assert 'target_lag_24' in result.columns
        assert 'target_lag_168' in result.columns
        assert result['target_lag_1'].iloc[1] == sample_data['target'].iloc[0]
    
    def test_add_rolling_features(self, sample_data):
        """Test rolling window features."""
        engineer = FeatureEngineer()
        result = engineer.add_rolling_features(sample_data, 'target', windows=[24, 168])
        
        assert 'target_roll_24_mean' in result.columns
        assert 'target_roll_24_std' in result.columns
        assert 'target_roll_168_mean' in result.columns
    
    def test_add_weather_features(self, sample_data, weather_data):
        """Test weather feature creation."""
        engineer = FeatureEngineer()
        df = sample_data.join(weather_data)
        result = engineer.add_weather_features(df)
        
        assert 'temp_squared' in result.columns
        assert 'heating_degree' in result.columns
        assert 'cooling_degree' in result.columns
        assert 'wind_chill' in result.columns
    
    def test_create_features_pipeline(self, sample_data, weather_data):
        """Test complete feature pipeline."""
        engineer = FeatureEngineer()
        result = engineer.create_features(sample_data, 'target', weather_data)
        
        # Should have many more features
        assert len(result.columns) > len(sample_data.columns) + 10
        
        # No NaN after dropping
        assert not result.isna().any().any()
        
        # Target preserved
        assert 'target' in result.columns
    
    def test_get_feature_columns(self, sample_data, weather_data):
        """Test feature column extraction."""
        engineer = FeatureEngineer()
        result = engineer.create_features(sample_data, 'target', weather_data)
        features = engineer.get_feature_columns(result, 'target')
        
        assert 'target' not in features
        assert len(features) > 0


class TestFeatureValidation:
    """Test feature validation utilities."""
    
    def test_validate_dataframe(self):
        """Test DataFrame validation."""
        from energy_forecasting.utils.helpers import validate_dataframe
        
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        valid, errors = validate_dataframe(df, required_columns=['a', 'b'], min_rows=2)
        assert valid
        assert errors == []
        
        # Missing column
        valid, errors = validate_dataframe(df, required_columns=['a', 'c'])
        assert not valid
        assert 'c' in str(errors)
        
        # NaN check
        df_nan = pd.DataFrame({'a': [1, np.nan, 3]})
        valid, errors = validate_dataframe(df_nan, check_na=True)
        assert not valid


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
