"""
Data module for Energy Forecasting System.
"""
from energy_forecasting.data.loader import UCIHouseholdLoader, load_data
from energy_forecasting.data.weather import WeatherFetcher, fetch_weather_for_pipeline
from energy_forecasting.data.features import FeatureEngineer, create_features_pipeline
from energy_forecasting.data.preprocessing import (
    TimeSeriesPreprocessor,
    SequencePreprocessor,
    create_preprocessors
)
from energy_forecasting.data.split import (
    WalkForwardSplitter,
    TimeSeriesSplitter,
    PurgedWalkForwardSplitter,
    create_cv_splitter,
    temporal_train_test_split
)

__all__ = [
    # Loader
    "UCIHouseholdLoader",
    "load_data",
    # Weather
    "WeatherFetcher",
    "fetch_weather_for_pipeline",
    # Features
    "FeatureEngineer",
    "create_features_pipeline",
    # Preprocessing
    "TimeSeriesPreprocessor",
    "SequencePreprocessor",
    "create_preprocessors",
    # Split
    "WalkForwardSplitter",
    "TimeSeriesSplitter",
    "PurgedWalkForwardSplitter",
    "create_cv_splitter",
    "temporal_train_test_split",
]