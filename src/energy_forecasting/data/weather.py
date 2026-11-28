"""
Weather data fetching from Open-Meteo API with caching.
"""
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import logging
import hashlib
import json

from energy_forecasting.config import get_config

logger = logging.getLogger(__name__)


class WeatherFetcher:
    """Fetch weather data from Open-Meteo API with local caching."""
    
    BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or get_config().data.weather
        self.latitude = self.config.get('latitude', 48.8566)
        self.longitude = self.config.get('longitude', 2.3522)
        self.variables = self.config.get('variables', [
            'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m',
            'surface_pressure', 'cloud_cover'
        ])
        self.timezone = self.config.get('timezone', 'Europe/Paris')
        self.cache_dir = Path(self.config.get('cache_dir', 'data/external/weather_cache'))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _cache_key(self, start_date: str, end_date: str, hourly: List[str]) -> str:
        """Generate cache key from request parameters."""
        key_str = f"{self.latitude},{self.longitude},{start_date},{end_date},{','.join(hourly)}"
        return hashlib.md5(key_str.encode()).hexdigest() + ".parquet"
    
    def _get_cached(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load from cache if exists."""
        cache_path = self.cache_dir / cache_key
        if cache_path.exists():
            logger.debug(f"Loading weather from cache: {cache_key}")
            return pd.read_parquet(cache_path)
        return None
    
    def _save_cache(self, df: pd.DataFrame, cache_key: str):
        """Save to cache."""
        cache_path = self.cache_dir / cache_key
        df.to_parquet(cache_path)
        logger.debug(f"Saved weather to cache: {cache_key}")
    
    def fetch_historical(
        self,
        start_date: str,
        end_date: str,
        hourly: Optional[List[str]] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch historical weather data.
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            hourly: List of hourly variables to fetch
            use_cache: Whether to use cached data
        
        Returns:
            DataFrame with datetime index and weather variables
        """
        hourly = hourly or self.variables
        cache_key = self._cache_key(start_date, end_date, hourly)
        
        if use_cache:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached
        
        logger.info(f"Fetching weather from {start_date} to {end_date}")
        
        params = {
            'latitude': self.latitude,
            'longitude': self.longitude,
            'start_date': start_date,
            'end_date': end_date,
            'hourly': ','.join(hourly),
            'timezone': self.timezone,
        }
        
        response = requests.get(self.BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        # Convert to DataFrame
        df = pd.DataFrame(data['hourly'])
        df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time')
        df = df.sort_index()
        
        # Rename columns to be more descriptive
        rename_map = {
            'temperature_2m': 'temp_celsius',
            'relative_humidity_2m': 'humidity_pct',
            'wind_speed_10m': 'wind_speed_kmh',
            'surface_pressure': 'pressure_hpa',
            'cloud_cover': 'cloud_cover_pct',
        }
        df = df.rename(columns=rename_map)
        
        if use_cache:
            self._save_cache(df, cache_key)
        
        logger.info(f"Fetched {len(df)} hours of weather data")
        return df
    
    def fetch_forecast(
        self,
        days: int = 7,
        hourly: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fetch weather forecast for next N days."""
        hourly = hourly or self.variables
        
        params = {
            'latitude': self.latitude,
            'longitude': self.longitude,
            'forecast_days': days,
            'hourly': ','.join(hourly),
            'timezone': self.timezone,
        }
        
        logger.info(f"Fetching {days}-day weather forecast")
        
        response = requests.get(self.FORECAST_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        df = pd.DataFrame(data['hourly'])
        df['time'] = pd.to_datetime(df['time'])
        df = df.set_index('time')
        df = df.sort_index()
        
        rename_map = {
            'temperature_2m': 'temp_celsius',
            'relative_humidity_2m': 'humidity_pct',
            'wind_speed_10m': 'wind_speed_kmh',
            'surface_pressure': 'pressure_hpa',
            'cloud_cover': 'cloud_cover_pct',
        }
        df = df.rename(columns=rename_map)
        
        return df
    
    def fetch_for_data_range(
        self,
        data_index: pd.DatetimeIndex,
        buffer_days: int = 7
    ) -> pd.DataFrame:
        """Fetch weather covering the full range of a data index."""
        start = (data_index.min() - timedelta(days=buffer_days)).strftime('%Y-%m-%d')
        end = (data_index.max() + timedelta(days=buffer_days)).strftime('%Y-%m-%d')
        return self.fetch_historical(start, end)
    
    def align_with_data(
        self,
        weather_df: pd.DataFrame,
        data_df: pd.DataFrame,
        freq: str = '1H'
    ) -> pd.DataFrame:
        """Align weather data with energy data index."""
        # Ensure both have same frequency
        weather_df = weather_df.asfreq(freq).interpolate(method='time')
        
        # Reindex to match data index
        aligned = weather_df.reindex(data_df.index)
        
        # Forward/backward fill any remaining gaps
        aligned = aligned.ffill().bfill()
        
        return aligned


def fetch_weather_for_pipeline(
    train_idx: pd.DatetimeIndex,
    val_idx: pd.DatetimeIndex,
    test_idx: pd.DatetimeIndex,
    config: Optional[dict] = None
) -> Dict[str, pd.DataFrame]:
    """Fetch weather for all data splits."""
    fetcher = WeatherFetcher(config)
    
    all_indices = pd.DatetimeIndex.union(train_idx, val_idx)
    all_indices = all_indices.union(test_idx)
    
    weather = fetcher.fetch_for_data_range(all_indices)
    
    return {
        'train': fetcher.align_with_data(weather, pd.DataFrame(index=train_idx)),
        'val': fetcher.align_with_data(weather, pd.DataFrame(index=val_idx)),
        'test': fetcher.align_with_data(weather, pd.DataFrame(index=test_idx)),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test fetch
    fetcher = WeatherFetcher()
    df = fetcher.fetch_historical('2020-01-01', '2020-01-07')
    print(df.head())
    print(f"Shape: {df.shape}")