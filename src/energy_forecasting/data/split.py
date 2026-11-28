"""
Time series cross-validation and data splitting utilities.
"""
import numpy as np
import pandas as pd
from typing import Generator, Tuple, List, Optional
import logging

from energy_forecasting.config import get_config

logger = logging.getLogger(__name__)


class WalkForwardSplitter:
    """
    Walk-forward (rolling) cross-validation for time series.
    
    Each fold: train on expanding window, validate on fixed horizon.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        test_size: int = 168,  # Validation window size (hours)
        gap: int = 24,         # Gap between train and test
        expanding_window: bool = True,
        min_train_size: Optional[int] = None
    ):
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap = gap
        self.expanding_window = expanding_window
        self.min_train_size = min_train_size
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        groups: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate train/val indices for each fold."""
        n_samples = len(X)
        
        if self.min_train_size is None:
            self.min_train_size = n_samples // (self.n_splits + 1)
        
        # Calculate fold sizes
        total_test_size = self.n_splits * (self.test_size + self.gap)
        available_train = n_samples - total_test_size
        
        if available_train < self.min_train_size:
            raise ValueError(
                f"Not enough data for {self.n_splits} folds. "
                f"Need at least {self.min_train_size + total_test_size} samples, got {n_samples}"
            )
        
        # Generate splits
        for fold in range(self.n_splits):
            if self.expanding_window:
                # Expanding window: train grows from the series start, test moves forward
                train_start = 0
                train_end = self.min_train_size + fold * (self.test_size + self.gap)
            else:
                # Sliding window: fixed train size, window slides forward
                train_end = self.min_train_size + fold * (self.test_size + self.gap)
                train_start = train_end - self.min_train_size
            
            test_start = train_end + self.gap
            test_end = test_start + self.test_size
            
            if test_end > n_samples:
                break
            
            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_end)
            
            logger.info(
                f"Fold {fold + 1}: Train [{train_idx[0]}:{train_idx[-1]}] "
                f"({len(train_idx)}), Test [{test_idx[0]}:{test_idx[-1]}] ({len(test_idx)})"
            )
            
            yield train_idx, test_idx
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits


class TimeSeriesSplitter:
    """
    Simple time-based train/val/test split.
    """
    
    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ):
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
    
    def split(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split DataFrame by time order."""
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)
        
        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]
        test = df.iloc[val_end:]
        
        logger.info(f"Split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
        
        return train, val, test


class PurgedWalkForwardSplitter:
    """
    Purged walk-forward CV with embargo to prevent leakage.
    Based on Marcos Lopez de Prado's work.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        test_size: int = 168,
        purge_gap: int = 24,
        embargo_pct: float = 0.01
    ):
        self.n_splits = n_splits
        self.test_size = test_size
        self.purge_gap = purge_gap
        self.embargo_pct = embargo_pct
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        n_samples = len(X)
        embargo = int(n_samples * self.embargo_pct)
        
        fold_size = (n_samples - self.n_splits * (self.test_size + self.purge_gap + embargo)) // self.n_splits
        
        for fold in range(self.n_splits):
            test_start = fold * (fold_size + self.test_size + self.purge_gap + embargo) + fold_size
            test_end = test_start + self.test_size
            
            if test_end > n_samples:
                break
            
            # Purge: remove samples near test set
            purge_start = max(0, test_start - self.purge_gap)
            purge_end = min(n_samples, test_end + embargo)
            
            train_idx = np.concatenate([
                np.arange(0, purge_start),
                np.arange(purge_end, n_samples)
            ])
            test_idx = np.arange(test_start, test_end)
            
            yield train_idx, test_idx


def create_cv_splitter(config: Optional[dict] = None) -> WalkForwardSplitter:
    """Create CV splitter from config."""
    cv_config = config or get_config().training.cv
    
    return WalkForwardSplitter(
        n_splits=cv_config.get('n_splits', 5),
        test_size=cv_config.get('test_size', 168),
        gap=cv_config.get('gap', 24),
        expanding_window=cv_config.get('expanding_window', True)
    )


def temporal_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    gap: int = 0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simple temporal split with optional gap."""
    n = len(df)
    test_n = int(n * test_size)
    train_n = n - test_n - gap
    
    train = df.iloc[:train_n]
    test = df.iloc[train_n + gap:]
    
    return train, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test walk-forward
    n = 10000
    X = np.random.rand(n, 10)
    
    splitter = WalkForwardSplitter(n_splits=5, test_size=168, gap=24)
    for i, (train_idx, test_idx) in enumerate(splitter.split(X)):
        print(f"Fold {i}: Train {len(train_idx)}, Test {len(test_idx)}")