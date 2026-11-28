"""
Data loading utilities for UCI Household Power Consumption dataset.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import logging

from energy_forecasting.config import get_config

logger = logging.getLogger(__name__)


class UCIHouseholdLoader:
    """Loader for UCI Individual Household Electric Power Consumption dataset."""
    
    # Column names from UCI dataset
    COLUMNS = [
        'Date', 'Time', 'Global_active_power', 'Global_reactive_power',
        'Voltage', 'Global_intensity', 'Sub_metering_1', 'Sub_metering_2',
        'Sub_metering_3'
    ]
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or get_config().data
        self.raw_path = Path(self.config.raw_path)
    
    def load_raw(self) -> pd.DataFrame:
        """Load raw UCI dataset."""
        logger.info(f"Loading raw data from {self.raw_path}")
        
        if not self.raw_path.exists():
            raise FileNotFoundError(
                f"Raw data not found at {self.raw_path}. "
                "Please download from UCI repository."
            )
        
        # UCI dataset uses semicolon separator, '?' for missing values
        df = pd.read_csv(
            self.raw_path,
            sep=';',
            names=self.COLUMNS,
            header=0,
            na_values='?',
            low_memory=False
        )
        
        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
        return df
    
    def parse_datetime(self, df: pd.DataFrame) -> pd.DataFrame:
        """Combine Date and Time columns into Datetime index."""
        df = df.copy()
        df['Datetime'] = pd.to_datetime(
            df['Date'] + ' ' + df['Time'],
            format='%d/%m/%Y %H:%M:%S',
            errors='coerce'
        )
        df = df.drop(['Date', 'Time'], axis=1)
        df = df.set_index('Datetime')
        df = df.sort_index()
        return df
    
    def convert_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert all columns to numeric, handling missing values."""
        df = df.copy()
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df
    
    def resample_data(self, df: pd.DataFrame, freq: str = None) -> pd.DataFrame:
        """Resample to target frequency."""
        freq = freq or self.config.resample_freq
        logger.info(f"Resampling from 1min to {freq}")
        
        # For power data, use mean resampling
        df_resampled = df.resample(freq).mean()
        
        # Forward fill small gaps (up to 3 hours)
        df_resampled = df_resampled.ffill(limit=3 * (60 // pd.Timedelta(freq).seconds // 60))
        
        logger.info(f"Resampled to {len(df_resampled)} rows")
        return df_resampled
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/val/test based on config dates."""
        train = df[self.config.train_start:self.config.train_end]
        val = df[self.config.val_start:self.config.val_end]
        test = df[self.config.test_start:self.config.test_end]
        
        logger.info(f"Train: {len(train)} rows ({train.index.min()} to {train.index.max()})")
        logger.info(f"Val: {len(val)} rows ({val.index.min()} to {val.index.max()})")
        logger.info(f"Test: {len(test)} rows ({test.index.min()} to {test.index.max()})")
        
        return train, val, test
    
    def load_processed(self, split: str = 'train') -> pd.DataFrame:
        """Load preprocessed data from disk."""
        processed_path = Path(self.config.processed_path) / f"{split}.parquet"
        if not processed_path.exists():
            raise FileNotFoundError(f"Processed data not found: {processed_path}")
        return pd.read_parquet(processed_path)
    
    def save_processed(self, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
        """Save processed splits to disk."""
        processed_path = Path(self.config.processed_path)
        processed_path.mkdir(parents=True, exist_ok=True)
        
        train.to_parquet(processed_path / "train.parquet")
        val.to_parquet(processed_path / "val.parquet")
        test.to_parquet(processed_path / "test.parquet")
        
        logger.info(f"Saved processed data to {processed_path}")
    
    def run_pipeline(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run complete loading and preprocessing pipeline."""
        df = self.load_raw()
        df = self.parse_datetime(df)
        df = self.convert_numeric(df)
        df = self.resample_data(df)
        train, val, test = self.split_data(df)
        self.save_processed(train, val, test)
        return train, val, test


def load_data(config: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience function to load processed data."""
    loader = UCIHouseholdLoader(config)
    return loader.run_pipeline()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train, val, test = load_data()
    print(f"Train shape: {train.shape}")
    print(f"Val shape: {val.shape}")
    print(f"Test shape: {test.shape}")