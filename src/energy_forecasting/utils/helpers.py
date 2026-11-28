"""
Utility functions for energy forecasting.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
import hashlib
import json
import pickle
from datetime import datetime, timedelta


def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def reduce_memory_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Reduce DataFrame memory usage by downcasting numeric types."""
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object and col_type.name != 'category':
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    
    if verbose:
        print(f'Memory usage: {start_mem:.2f} MB -> {end_mem:.2f} MB '
              f'({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')
    
    return df


def create_time_features(
    timestamps: pd.DatetimeIndex,
    prefix: str = ''
) -> pd.DataFrame:
    """Create comprehensive time features from timestamps."""
    df = pd.DataFrame(index=timestamps)
    p = prefix + '_' if prefix else ''
    
    # Basic
    df[f'{p}hour'] = timestamps.hour
    df[f'{p}day_of_week'] = timestamps.dayofweek
    df[f'{p}day_of_month'] = timestamps.day
    df[f'{p}day_of_year'] = timestamps.dayofyear
    df[f'{p}week_of_year'] = timestamps.isocalendar().week
    df[f'{p}month'] = timestamps.month
    df[f'{p}quarter'] = timestamps.quarter
    df[f'{p}year'] = timestamps.year
    
    # Cyclical
    df[f'{p}hour_sin'] = np.sin(2 * np.pi * df[f'{p}hour'] / 24)
    df[f'{p}hour_cos'] = np.cos(2 * np.pi * df[f'{p}hour'] / 24)
    df[f'{p}dow_sin'] = np.sin(2 * np.pi * df[f'{p}day_of_week'] / 7)
    df[f'{p}dow_cos'] = np.cos(2 * np.pi * df[f'{p}day_of_week'] / 7)
    df[f'{p}doy_sin'] = np.sin(2 * np.pi * df[f'{p}day_of_year'] / 365.25)
    df[f'{p}doy_cos'] = np.cos(2 * np.pi * df[f'{p}day_of_year'] / 365.25)
    df[f'{p}month_sin'] = np.sin(2 * np.pi * df[f'{p}month'] / 12)
    df[f'{p}month_cos'] = np.cos(2 * np.pi * df[f'{p}month'] / 12)
    
    # Binary
    df[f'{p}is_weekend'] = (df[f'{p}day_of_week'] >= 5).astype(int)
    df[f'{p}is_month_start'] = timestamps.is_month_start.astype(int)
    df[f'{p}is_month_end'] = timestamps.is_month_end.astype(int)
    df[f'{p}is_quarter_start'] = timestamps.is_quarter_start.astype(int)
    df[f'{p}is_quarter_end'] = timestamps.is_quarter_end.astype(int)
    df[f'{p}is_year_start'] = timestamps.is_year_start.astype(int)
    df[f'{p}is_year_end'] = timestamps.is_year_end.astype(int)
    
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: List[int],
    fill_value: float = np.nan
) -> pd.DataFrame:
    """Add lag features for target column."""
    df = df.copy()
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    if fill_value is not np.nan:
        lag_cols = [f'{target_col}_lag_{lag}' for lag in lags]
        df[lag_cols] = df[lag_cols].fillna(fill_value)
    
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: List[int],
    stats: List[str] = None,
    shift: int = 1
) -> pd.DataFrame:
    """Add rolling window features."""
    if stats is None:
        stats = ['mean', 'std', 'min', 'max']
    
    df = df.copy()
    
    for window in windows:
        roller = df[target_col].shift(shift).rolling(window=window, min_periods=1)
        
        for stat in stats:
            col_name = f'{target_col}_roll_{window}_{stat}'
            if stat == 'mean':
                df[col_name] = roller.mean()
            elif stat == 'std':
                df[col_name] = roller.std()
            elif stat == 'min':
                df[col_name] = roller.min()
            elif stat == 'max':
                df[col_name] = roller.max()
            elif stat == 'median':
                df[col_name] = roller.median()
            elif stat == 'skew':
                df[col_name] = roller.skew()
            elif stat == 'kurt':
                df[col_name] = roller.kurt()
    
    return df


def add_expanding_features(
    df: pd.DataFrame,
    target_col: str,
    min_periods: int = 24,
    shift: int = 1
) -> pd.DataFrame:
    """Add expanding window features."""
    df = df.copy()
    
    expanding = df[target_col].shift(shift).expanding(min_periods=min_periods)
    
    df[f'{target_col}_expanding_mean'] = expanding.mean()
    df[f'{target_col}_expanding_std'] = expanding.std()
    df[f'{target_col}_expanding_min'] = expanding.min()
    df[f'{target_col}_expanding_max'] = expanding.max()
    
    return df


def create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    sequence_length: int,
    prediction_length: int,
    stride: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sequences for sequence models."""
    n_samples = len(X)
    
    if n_samples < sequence_length + prediction_length:
        raise ValueError(
            f"Not enough samples: {n_samples} < {sequence_length + prediction_length}"
        )
    
    n_sequences = (n_samples - sequence_length - prediction_length) // stride + 1
    
    X_seq = np.zeros((n_sequences, sequence_length, X.shape[1]))
    y_seq = np.zeros((n_sequences, prediction_length))
    
    for i in range(n_sequences):
        start = i * stride
        end = start + sequence_length
        X_seq[i] = X[start:end]
        y_seq[i] = y[end:end + prediction_length].ravel()
    
    return X_seq, y_seq


def inverse_transform_predictions(
    predictions: np.ndarray,
    scaler: Any,
    target_col_idx: int = 0
) -> np.ndarray:
    """Inverse transform predictions using fitted scaler."""
    # For StandardScaler
    if hasattr(scaler, 'inverse_transform'):
        # Create dummy array with correct shape
        dummy = np.zeros((len(predictions), scaler.n_features_in_))
        dummy[:, target_col_idx] = predictions.ravel()
        return scaler.inverse_transform(dummy)[:, target_col_idx]
    
    return predictions


def save_json(data: Any, path: Union[str, Path], indent: int = 2):
    """Save data to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=indent, default=str)


def load_json(path: Union[str, Path]) -> Any:
    """Load data from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def save_pickle(obj: Any, path: Union[str, Path]):
    """Save object to pickle file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(path: Union[str, Path]) -> Any:
    """Load object from pickle file."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def hash_dataframe(df: pd.DataFrame) -> str:
    """Compute hash of DataFrame for caching."""
    return hashlib.md5(
        pd.util.hash_pandas_object(df, index=True).values
    ).hexdigest()


def timer(func):
    """Decorator to time function execution."""
    import functools
    import time
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"{func.__name__} took {elapsed:.3f}s")
        return result
    return wrapper


def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator to retry function on failure."""
    import functools
    import time
    
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            current_delay = delay
            
            while attempts < max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempts += 1
                    if attempts >= max_attempts:
                        raise
                    print(f"Attempt {attempts} failed: {e}. Retrying in {current_delay}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            return None
        return wrapper
    return decorator


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str] = None,
    min_rows: int = 1,
    check_na: bool = True
) -> Tuple[bool, List[str]]:
    """Validate DataFrame meets requirements."""
    errors = []
    
    if len(df) < min_rows:
        errors.append(f"DataFrame has {len(df)} rows, minimum {min_rows} required")
    
    if required_columns:
        missing = set(required_columns) - set(df.columns)
        if missing:
            errors.append(f"Missing columns: {missing}")
    
    if check_na:
        na_cols = df.columns[df.isna().any()].tolist()
        if na_cols:
            errors.append(f"Columns with NaN: {na_cols}")
    
    return len(errors) == 0, errors


def split_dataframe_by_time(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    time_column: str = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame by time order."""
    if time_column and time_column in df.columns:
        df = df.sort_values(time_column)
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    
    return train, val, test


if __name__ == "__main__":
    # Test helpers
    np.random.seed(42)
    
    # Create test DataFrame
    dates = pd.date_range('2020-01-01', periods=1000, freq='1H')
    df = pd.DataFrame({
        'timestamp': dates,
        'value': np.random.randn(1000).cumsum() + 10,
        'feature1': np.random.randn(1000),
        'feature2': np.random.randn(1000) * 10,
    })
    df.set_index('timestamp', inplace=True)
    
    # Test memory reduction
    df = reduce_memory_usage(df)
    
    # Test time features
    time_features = create_time_features(df.index)
    print(f"Time features shape: {time_features.shape}")
    print(f"Columns: {list(time_features.columns)}")
    
    # Test lag features
    df = add_lag_features(df, 'value', [1, 24, 168])
    print(f"\nWith lags: {df.shape}")
    
    # Test rolling features
    df = add_rolling_features(df, 'value', [24, 168])
    print(f"With rolling: {df.shape}")