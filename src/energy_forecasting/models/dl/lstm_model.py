"""
LSTM model for time series forecasting using PyTorch.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from energy_forecasting.models.base import BaseForecaster

logger = logging.getLogger(__name__)


class LSTMModel(nn.Module):
    """LSTM neural network for time series forecasting."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        output_size: int = 1,
        prediction_length: int = 24
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.output_size = output_size
        self.prediction_length = prediction_length
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output projection
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # For multi-step forecasting, we can either:
        # 1. Predict all steps at once (sequence-to-sequence)
        # 2. Use autoregressive decoding
        # Here we use a simple approach: predict all steps from last hidden state
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size * prediction_length)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Output tensor of shape (batch_size, prediction_length, output_size)
        """
        batch_size = x.size(0)
        
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use last hidden state
        if self.bidirectional:
            # Concatenate forward and backward last hidden states
            h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h_last = h_n[-1]
        
        # Project to prediction
        out = self.fc(h_last)
        
        # Reshape to (batch, prediction_length, output_size)
        out = out.view(batch_size, self.prediction_length, self.output_size)
        
        return out


class LSTMForecaster(BaseForecaster):
    """LSTM forecaster for time series."""
    
    def __init__(
        self,
        name: str = "lstm",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, horizon, prediction_length, config)
        
        # Model parameters
        self.hidden_size = self.config.get('hidden_size', 128)
        self.num_layers = self.config.get('num_layers', 2)
        self.dropout = self.config.get('dropout', 0.2)
        self.bidirectional = self.config.get('bidirectional', True)
        self.sequence_length = self.config.get('sequence_length', 168)
        self.batch_size = self.config.get('batch_size', 64)
        self.learning_rate = self.config.get('learning_rate', 0.001)
        self.epochs = self.config.get('epochs', 100)
        self.patience = self.config.get('patience', 15)
        self.device = self.config.get('device', 'auto')
        
        # Training components
        self.model: Optional[LSTMModel] = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.scheduler = None
        
        # For inverse transform
        self.target_scaler = None
        self.feature_scaler = None
    
    def _get_device(self) -> torch.device:
        """Get torch device."""
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)
    
    def _create_dataloaders(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        shuffle_train: bool = False
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        """Create PyTorch DataLoaders."""
        device = self._get_device()
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(device)
        y_tensor = torch.FloatTensor(y).to(device)
        
        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle_train
        )
        
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val).to(device)
            y_val_tensor = torch.FloatTensor(y_val).to(device)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, val_loader
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'LSTMForecaster':
        """Fit LSTM model."""
        logger.info(f"Fitting LSTM for horizon {self.horizon}h")
        
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        else:
            self.feature_names = [f'f{i}' for i in range(X.shape[1])]
        
        # Convert to numpy
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        if X_val is not None and isinstance(X_val, pd.DataFrame):
            X_val = X_val.values
        if y_val is not None and isinstance(y_val, pd.Series):
            y_val = y_val.values
        
        # Ensure 3D input: (samples, seq_len, features)
        if X.ndim == 2:
            # Reshape if needed - assume sequence_length is handled externally
            pass
        
        input_size = X.shape[-1]
        
        # Create model
        self.model = LSTMModel(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
            output_size=1,
            prediction_length=self.prediction_length
        ).to(self._get_device())
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5, verbose=True
        )
        
        # Data loaders
        train_loader, val_loader = self._create_dataloaders(X, y, X_val, y_val)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                self.optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                loss = self.criterion(outputs.squeeze(-1), batch_y)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validation
            val_loss = 0.0
            if val_loader:
                self.model.eval()
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = self.model(batch_X)
                        loss = self.criterion(outputs.squeeze(-1), batch_y)
                        val_loss += loss.item()
                
                val_loss /= len(val_loader)
                val_losses.append(val_loss)
                
                # Scheduler step
                self.scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model
                    best_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
        
        # Load best model
        if val_loader and 'best_state' in locals():
            self.model.load_state_dict(best_state)
        
        self.is_fitted = True
        self.fitted_at = pd.Timestamp.now()
        
        self.training_history = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'best_epoch': len(train_losses) - patience_counter - 1,
            'train_samples': [len(X)],
        }
        
        logger.info(f"LSTM fitted: best_val_loss={best_val_loss:.4f}")
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        # Convert to numpy
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Ensure 3D
        if X.ndim == 2:
            # Single sample - add batch dim
            X = X[np.newaxis, ...]
        
        # Convert to tensor
        device = self._get_device()
        X_tensor = torch.FloatTensor(X).to(device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            preds = outputs.cpu().numpy()
        
        # Return shape: (batch, horizon) or (horizon,)
        if preds.shape[0] == 1:
            return preds[0, :horizon, 0]
        return preds[:, :horizon, 0]
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        n_samples: int = 100,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with prediction intervals using Monte Carlo dropout."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        # Convert to numpy
        if isinstance(X, pd.DataFrame):
            X = X.values
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        
        device = self._get_device()
        X_tensor = torch.FloatTensor(X).to(device)
        
        # Enable dropout at inference (Monte Carlo dropout)
        self.model.train()  # This enables dropout
        
        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                outputs = self.model(X_tensor)
                preds = outputs.cpu().numpy()
                if preds.shape[0] == 1:
                    predictions.append(preds[0, :horizon, 0])
                else:
                    predictions.append(preds[:, :horizon, 0])
        
        predictions = np.array(predictions)  # (n_samples, horizon) or (n_samples, batch, horizon)
        
        # Compute statistics
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        from scipy import stats
        z = stats.norm.ppf(1 - alpha / 2)
        lower = mean_pred - z * std_pred
        upper = mean_pred + z * std_pred
        
        return mean_pred, lower, upper
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'model_state': self.model.state_dict() if self.model else None,
            'model_config': {
                'input_size': len(self.feature_names),
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout,
                'bidirectional': self.bidirectional,
                'output_size': 1,
                'prediction_length': self.prediction_length,
            },
            'feature_names': self.feature_names,
            'optimizer_state': self.optimizer.state_dict() if self.optimizer else None,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.feature_names = state['feature_names']
        model_config = state['model_config']
        
        self.model = LSTMModel(**model_config).to(self._get_device())
        
        if state['model_state']:
            self.model.load_state_dict(state['model_state'])
            self.is_fitted = True
        
        if state['optimizer_state'] and self.optimizer:
            self.optimizer.load_state_dict(state['optimizer_state'])
    
    def save(self, path: Union[str, Path]):
        """Save model including PyTorch state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_dict = {
            'name': self.name,
            'horizon': self.horizon,
            'prediction_length': self.prediction_length,
            'config': self.config,
            'is_fitted': self.is_fitted,
            'fitted_at': self.fitted_at.isoformat() if self.fitted_at else None,
            'training_history': self.training_history,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'model_state': self._get_model_state(),
        }
        
        import joblib
        joblib.dump(save_dict, path)
        logger.info(f"Saved LSTM model to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'LSTMForecaster':
        import joblib
        data = joblib.load(path)
        
        model = cls(
            name=data['name'],
            horizon=data['horizon'],
            prediction_length=data['prediction_length'],
            config=data['config']
        )
        
        model.is_fitted = data['is_fitted']
        model.fitted_at = pd.Timestamp(data['fitted_at']) if data['fitted_at'] else None
        model.training_history = data['training_history']
        model.feature_names = data['feature_names']
        model.target_name = data['target_name']
        model._set_model_state(data['model_state'])
        
        logger.info(f"Loaded LSTM model from {path}")
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick test
    np.random.seed(42)
    n_samples = 1000
    seq_len = 24
    n_features = 10
    
    X = np.random.randn(n_samples, seq_len, n_features)
    y = np.random.randn(n_samples, 24)  # 24-step forecast
    
    split = int(n_samples * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    model = LSTMForecaster(
        horizon=24,
        prediction_length=24,
        config={'epochs': 5, 'patience': 3, 'batch_size': 32}
    )
    model.fit(X_train, y_train, X_val, y_val)
    preds = model.predict(X_val[:5])
    print(f"Predictions shape: {preds.shape}")