"""
Data preprocessing: scaling, encoding, missing value handling.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import logging

from energy_forecasting.config import get_config

logger = logging.getLogger(__name__)


class TimeSeriesPreprocessor:
    """Preprocessing pipeline for time series data."""
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.scalers: Dict[str, object] = {}
        self.target_scaler = None
        self.feature_columns: List[str] = []
        self.target_column: str = ""
        self.is_fitted = False
    
    def fit(
        self,
        df: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        scaler_type: str = "standard"
    ) -> 'TimeSeriesPreprocessor':
        """Fit preprocessor on training data."""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
        
        self.target_column = target_column
        
        if feature_columns is None:
            # Exclude target and any non-numeric columns
            self.feature_columns = [
                c for c in df.columns 
                if c != target_column and pd.api.types.is_numeric_dtype(df[c])
            ]
        else:
            self.feature_columns = feature_columns
        
        # Select scaler
        scaler_map = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler(),
        }
        scaler = scaler_map.get(scaler_type, StandardScaler())
        
        # Fit feature scaler
        X = df[self.feature_columns].values
        self.scalers['features'] = scaler.fit(X)
        
        # Fit target scaler separately
        y = df[[target_column]].values
        self.target_scaler = StandardScaler().fit(y)
        
        self.is_fitted = True
        logger.info(f"Fitted preprocessor on {len(self.feature_columns)} features")
        
        return self
    
    def transform(
        self,
        df: pd.DataFrame,
        scale_target: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform data using fitted scalers."""
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        X = df[self.feature_columns].values
        X_scaled = self.scalers['features'].transform(X)
        
        y_scaled = None
        if scale_target and self.target_column in df.columns:
            y = df[[self.target_column]].values
            y_scaled = self.target_scaler.transform(y).ravel()
        
        return X_scaled, y_scaled
    
    def fit_transform(
        self,
        df: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        scaler_type: str = "standard"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit and transform in one step."""
        self.fit(df, target_column, feature_columns, scaler_type)
        return self.transform(df, scale_target=True)
    
    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform target predictions."""
        if self.target_scaler is None:
            raise ValueError("Target scaler not fitted.")
        return self.target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()
    
    def inverse_transform_features(self, X_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform features."""
        return self.scalers['features'].inverse_transform(X_scaled)
    
    def save(self, path: Union[str, Path]):
        """Save preprocessor to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'scalers': self.scalers,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'is_fitted': self.is_fitted,
        }, path)
        logger.info(f"Saved preprocessor to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'TimeSeriesPreprocessor':
        """Load preprocessor from disk."""
        data = joblib.load(path)
        preprocessor = cls()
        preprocessor.scalers = data['scalers']
        preprocessor.target_scaler = data['target_scaler']
        preprocessor.feature_columns = data['feature_columns']
        preprocessor.target_column = data['target_column']
        preprocessor.is_fitted = data['is_fitted']
        logger.info(f"Loaded preprocessor from {path}")
        return preprocessor


class SequencePreprocessor:
    """Preprocessor for sequence models (LSTM, N-BEATS, TFT)."""
    
    def __init__(
        self,
        sequence_length: int = 168,
        prediction_length: int = 24,
        stride: int = 1,
        config: Optional[dict] = None
    ):
        self.sequence_length = sequence_length
        self.prediction_length = prediction_length
        self.stride = stride
        self.config = config or {}
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_columns: List[str] = []
        self.target_column: str = ""
        self.is_fitted = False
    
    def fit(
        self,
        df: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None
    ) -> 'SequencePreprocessor':
        from sklearn.preprocessing import StandardScaler
        
        self.target_column = target_column
        
        if feature_columns is None:
            self.feature_columns = [
                c for c in df.columns 
                if c != target_column and pd.api.types.is_numeric_dtype(df[c])
            ]
        else:
            self.feature_columns = feature_columns
        
        # Fit scalers
        self.feature_scaler = StandardScaler().fit(df[self.feature_columns])
        self.target_scaler = StandardScaler().fit(df[[target_column]])
        
        self.is_fitted = True
        return self
    
    def transform(
        self,
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for training."""
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted.")
        
        # Scale data
        features_scaled = self.feature_scaler.transform(df[self.feature_columns])
        target_scaled = self.target_scaler.transform(df[[self.target_column]]).ravel()
        
        # Create sequences
        X, y = self._create_sequences(features_scaled, target_scaled)
        
        return X, y
    
    def _create_sequences(
        self,
        features: np.ndarray,
        target: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding window sequences."""
        X, y = [], []
        
        for i in range(0, len(features) - self.sequence_length - self.prediction_length + 1, self.stride):
            X.append(features[i:i + self.sequence_length])
            y.append(target[i + self.sequence_length:i + self.sequence_length + self.prediction_length])
        
        return np.array(X), np.array(y)
    
    def create_prediction_sequence(
        self,
        df: pd.DataFrame
    ) -> np.ndarray:
        """Create sequence for inference (last sequence_length rows)."""
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted.")
        
        features_scaled = self.feature_scaler.transform(df[self.feature_columns].iloc[-self.sequence_length:])
        return features_scaled[np.newaxis, ...]  # Add batch dimension
    
    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform predictions."""
        if y_scaled.ndim == 3:  # [batch, seq, features]
            shape = y_scaled.shape
            y_scaled = y_scaled.reshape(-1, shape[-1])
            y_inv = self.target_scaler.inverse_transform(y_scaled)
            return y_inv.reshape(shape)
        return self.target_scaler.inverse_transform(y_scaled)
    
    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'feature_scaler': self.feature_scaler,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'sequence_length': self.sequence_length,
            'prediction_length': self.prediction_length,
            'stride': self.stride,
            'is_fitted': self.is_fitted,
        }, path)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'SequencePreprocessor':
        data = joblib.load(path)
        preprocessor = cls(
            sequence_length=data['sequence_length'],
            prediction_length=data['prediction_length'],
            stride=data['stride']
        )
        preprocessor.feature_scaler = data['feature_scaler']
        preprocessor.target_scaler = data['target_scaler']
        preprocessor.feature_columns = data['feature_columns']
        preprocessor.target_column = data['target_column']
        preprocessor.is_fitted = data['is_fitted']
        return preprocessor


def create_preprocessors(
    train_df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    sequence_length: int = 168,
    prediction_length: int = 24
) -> Tuple[TimeSeriesPreprocessor, SequencePreprocessor]:
    """Create and fit both preprocessors."""
    
    # Tabular preprocessor
    tabular_preprocessor = TimeSeriesPreprocessor()
    tabular_preprocessor.fit(train_df, target_col, feature_cols)
    
    # Sequence preprocessor
    seq_preprocessor = SequencePreprocessor(
        sequence_length=sequence_length,
        prediction_length=prediction_length
    )
    seq_preprocessor.fit(train_df, target_col, feature_cols)
    
    return tabular_preprocessor, seq_preprocessor


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test
    idx = pd.date_range('2020-01-01', periods=1000, freq='1H')
    df = pd.DataFrame({
        'target': np.random.rand(1000) * 5,
        'feat1': np.random.rand(1000),
        'feat2': np.random.rand(1000) * 10,
    }, index=idx)
    
    preprocessor = TimeSeriesPreprocessor()
    X, y = preprocessor.fit_transform(df, 'target')
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    # Test inverse
    y_inv = preprocessor.inverse_transform_target(y)
    print(f"Inverse match: {np.allclose(y_inv, df['target'].values)}")