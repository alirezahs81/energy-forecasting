#!/usr/bin/env python
"""
Download UCI Household Power Consumption dataset.
"""
import os
import sys
import logging
import argparse
from pathlib import Path
import urllib.request
import zipfile

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_forecasting.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# UCI dataset URL
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
DATASET_NAME = "household_power_consumption.txt"


def download_dataset(output_dir: Path, force: bool = False) -> Path:
    """Download and extract UCI dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = output_dir / "household_power_consumption.zip"
    txt_path = output_dir / DATASET_NAME
    
    if txt_path.exists() and not force:
        logger.info(f"Dataset already exists at {txt_path}")
        return txt_path
    
    logger.info(f"Downloading dataset from {UCI_URL}")
    
    try:
        # Download zip
        urllib.request.urlretrieve(UCI_URL, zip_path)
        logger.info(f"Downloaded to {zip_path}")
        
        # Extract
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        
        logger.info(f"Extracted to {output_dir}")
        
        # Clean up zip
        zip_path.unlink()
        
        # Verify
        if txt_path.exists():
            logger.info(f"Dataset ready: {txt_path}")
            return txt_path
        else:
            raise FileNotFoundError(f"Extracted file not found: {txt_path}")
            
    except Exception as e:
        logger.error(f"Download failed: {e}")
        # Clean up partial download
        if zip_path.exists():
            zip_path.unlink()
        raise


def create_sample_data(output_dir: Path, n_samples: int = 10000) -> Path:
    """Create synthetic sample data for testing."""
    import numpy as np
    import pandas as pd
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic data similar to UCI format
    dates = pd.date_range('2006-12-16', periods=n_samples, freq='1min')
    
    # Simulate realistic power consumption patterns
    base_load = 1.5  # kW base
    daily_pattern = np.sin(2 * np.pi * (dates.hour + dates.minute/60) / 24) * 1.0
    weekly_pattern = np.sin(2 * np.pi * dates.dayofweek / 7) * 0.3
    noise = np.random.randn(n_samples) * 0.2
    
    global_active = base_load + daily_pattern + weekly_pattern + noise
    global_active = np.maximum(global_active, 0.1)  # Minimum load
    
    # Other features
    global_reactive = global_active * 0.1 + np.random.randn(n_samples) * 0.05
    voltage = 240 + np.random.randn(n_samples) * 2
    global_intensity = global_active * 1000 / voltage
    
    sub1 = np.random.randn(n_samples) * 0.5 + 0.5
    sub2 = np.random.randn(n_samples) * 0.3 + 0.2
    sub3 = np.random.randn(n_samples) * 0.2 + 0.1
    
    # Create DataFrame in UCI format
    df = pd.DataFrame({
        'Date': dates.strftime('%d/%m/%Y'),
        'Time': dates.strftime('%H:%M:%S'),
        'Global_active_power': np.round(global_active, 3),
        'Global_reactive_power': np.round(global_reactive, 3),
        'Voltage': np.round(voltage, 1),
        'Global_intensity': np.round(global_intensity, 1),
        'Sub_metering_1': np.round(sub1, 3),
        'Sub_metering_2': np.round(sub2, 3),
        'Sub_metering_3': np.round(sub3, 3),
    })
    
    # Add some missing values
    mask = np.random.rand(n_samples, 9) < 0.01
    for i, col in enumerate(df.columns):
        df.loc[mask[:, i], col] = '?'
    
    output_path = output_dir / "household_power_consumption_sample.txt"
    df.to_csv(output_path, sep=';', index=False)
    
    logger.info(f"Created sample data: {output_path} ({n_samples} samples)")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Download UCI Household Power Consumption dataset")
    parser.add_argument(
        "--output-dir", "-o",
        default="data/raw",
        help="Output directory for dataset"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-download even if file exists"
    )
    parser.add_argument(
        "--sample", "-s",
        action="store_true",
        help="Create synthetic sample data instead of downloading"
    )
    parser.add_argument(
        "--n-samples", "-n",
        type=int,
        default=10000,
        help="Number of samples for synthetic data"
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
    
    if args.sample:
        create_sample_data(output_dir, args.n_samples)
    else:
        download_dataset(output_dir, force=args.force)


if __name__ == "__main__":
    main()