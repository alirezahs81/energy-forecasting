#!/usr/bin/env python
"""
Fetch historical weather data from Open-Meteo API.
"""
import os
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_forecasting.utils.logging import setup_logging
from energy_forecasting.data.weather import WeatherFetcher

logger = logging.getLogger(__name__)


def fetch_weather_for_daterange(
    start_date: str,
    end_date: str,
    output_dir: Path,
    latitude: float = 48.8566,
    longitude: float = 2.3522,
    variables: list = None,
    timezone: str = "Europe/Paris",
    use_cache: bool = True
) -> Path:
    """Fetch weather data for a date range."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fetcher = WeatherFetcher({
        'latitude': latitude,
        'longitude': longitude,
        'timezone': timezone,
        'cache_dir': str(output_dir / "weather_cache"),
    })
    
    if variables:
        fetcher.variables = variables
    
    logger.info(f"Fetching weather from {start_date} to {end_date}")
    logger.info(f"Location: {latitude}, {longitude}")
    
    try:
        df = fetcher.fetch_historical(
            start_date=start_date,
            end_date=end_date,
            use_cache=use_cache
        )
        
        # Save
        output_path = output_dir / f"weather_{start_date}_to_{end_date}.parquet"
        df.to_parquet(output_path)
        
        logger.info(f"Saved weather data to {output_path}")
        logger.info(f"Shape: {df.shape}, Columns: {list(df.columns)}")
        logger.info(f"Date range: {df.index.min()} to {df.index.max()}")
        
        return output_path
        
    except Exception as e:
        logger.error(f"Failed to fetch weather: {e}")
        raise


def fetch_weather_for_existing_data(
    data_path: Path,
    output_dir: Path,
    buffer_days: int = 7,
    **kwargs
) -> Path:
    """Fetch weather matching an existing dataset's date range."""
    logger.info(f"Loading data from {data_path}")
    
    # Load energy data to get date range
    if data_path.suffix == '.parquet':
        energy_df = pd.read_parquet(data_path)
    elif data_path.suffix == '.csv':
        energy_df = pd.read_csv(data_path)
    else:
        # Try to parse as UCI format
        from energy_forecasting.data.loader import UCIHouseholdLoader
        loader = UCIHouseholdLoader()
        energy_df = loader.load_raw()
        energy_df = loader.parse_datetime(energy_df)
        energy_df = loader.convert_numeric(energy_df)
        energy_df = loader.resample_data(energy_df)
    
    # Get date range
    if 'Datetime' in energy_df.columns:
        dates = pd.to_datetime(energy_df['Datetime'])
    elif energy_df.index.name == 'Datetime':
        dates = energy_df.index
    else:
        dates = energy_df.index
    
    start = (dates.min() - timedelta(days=buffer_days)).strftime('%Y-%m-%d')
    end = (dates.max() + timedelta(days=buffer_days)).strftime('%Y-%m-%d')
    
    logger.info(f"Data date range: {dates.min()} to {dates.max()}")
    logger.info(f"Fetching weather for: {start} to {end}")
    
    return fetch_weather_for_daterange(start, end, output_dir, **kwargs)


def align_weather_with_data(
    weather_path: Path,
    data_path: Path,
    output_path: Path,
    freq: str = '1H'
):
    """Align weather data with energy data."""
    logger.info(f"Loading weather from {weather_path}")
    logger.info(f"Loading data from {data_path}")
    
    weather_df = pd.read_parquet(weather_path)
    
    if data_path.suffix == '.parquet':
        energy_df = pd.read_parquet(data_path)
    else:
        from energy_forecasting.data.loader import UCIHouseholdLoader
        loader = UCIHouseholdLoader()
        energy_df = loader.load_raw()
        energy_df = loader.parse_datetime(energy_df)
        energy_df = loader.convert_numeric(energy_df)
        energy_df = loader.resample_data(energy_df)
    
    # Align
    fetcher = WeatherFetcher()
    aligned = fetcher.align_with_data(weather_df, energy_df, freq=freq)
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(output_path)
    
    logger.info(f"Aligned weather saved to {output_path}")
    logger.info(f"Shape: {aligned.shape}")
    
    return aligned


def main():
    parser = argparse.ArgumentParser(description="Fetch weather data from Open-Meteo")
    parser.add_argument(
        "--start-date", "-s",
        help="Start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end-date", "-e",
        help="End date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--data-path", "-d",
        help="Path to existing energy data (to fetch matching weather)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="data/external",
        help="Output directory"
    )
    parser.add_argument(
        "--latitude", "-lat",
        type=float,
        default=48.8566,
        help="Latitude"
    )
    parser.add_argument(
        "--longitude", "-lon",
        type=float,
        default=2.3522,
        help="Longitude"
    )
    parser.add_argument(
        "--timezone", "-tz",
        default="Europe/Paris",
        help="Timezone"
    )
    parser.add_argument(
        "--buffer-days", "-b",
        type=int,
        default=7,
        help="Buffer days around data range"
    )
    parser.add_argument(
        "--align", "-a",
        action="store_true",
        help="Align weather with energy data"
    )
    parser.add_argument(
        "--aligned-output",
        help="Output path for aligned weather"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Don't use cached weather data"
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level"
    )
    
    args = parser.parse_args()
    
    setup_logging(level=args.log_level)
    
    output_dir = Path(args.output_dir)
    
    if args.data_path:
        # Fetch weather matching existing data
        weather_path = fetch_weather_for_existing_data(
            Path(args.data_path),
            output_dir,
            buffer_days=args.buffer_days,
            latitude=args.latitude,
            longitude=args.longitude,
            timezone=args.timezone,
            use_cache=not args.no_cache
        )
        
        if args.align and args.aligned_output:
            align_weather_with_data(
                weather_path,
                Path(args.data_path),
                Path(args.aligned_output)
            )
    elif args.start_date and args.end_date:
        # Fetch for specific date range
        fetch_weather_for_daterange(
            args.start_date,
            args.end_date,
            output_dir,
            latitude=args.latitude,
            longitude=args.longitude,
            timezone=args.timezone,
            use_cache=not args.no_cache
        )
    else:
        parser.error("Either --data-path or --start-date/--end-date required")


if __name__ == "__main__":
    main()