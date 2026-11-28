"""
N-BEATS model for time series forecasting using PyTorch.
Based on: "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting"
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


class NBeatsBlock(nn.Module):
    """Generic N-BEATS block (trend or seasonality)."""
    
    def __init__(
        self,
        input_size: int,
        theta_size: int,
        num_layers: int = 4,
        layer_width: int = 256,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.input_size = input_size
        self.theta_size = theta_size
        
        # Fully connected layers
        layers = []
        prev_size = input_size
        for _ in range(num_layers):
            layers.append(nn.Linear(prev_size, layer_width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = layer_width
        
        self.fc_stack = nn.Sequential(*layers)
        self.theta_proj = nn.Linear(layer_width, theta_size)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch_size, input_size)
            
        Returns:
            Tuple of (backcast, forecast)
        """
        theta = self.theta_proj(self.fc_stack(x))
        
        # Split theta into backcast and forecast parameters
        backcast_theta = theta[:, :self.input_size]
        forecast_theta = theta[:, self.input_size:]
        
        # Basis functions (identity for generic)
        backcast = backcast_theta
        forecast = forecast_theta
        
        return backcast, forecast


class TrendBlock(NBeatsBlock):
    """Trend block with polynomial basis."""
    
    def __init__(
        self,
        input_size: int,
        forecast_size: int,
        num_layers: int = 4,
        layer_width: int = 256,
        dropout: float = 0.2,
        degree: int = 3
    ):
        theta_size = input_size + forecast_size
        super().__init__(input_size, theta_size, num_layers, layer_width, dropout)
        
        self.forecast_size = forecast_size
        self.degree = degree
        
        # Polynomial basis
        self.register_buffer(
            'backcast_basis',
            self._polynomial_basis(input_size, degree)
        )
        self.register_buffer(
            'forecast_basis',
            self._polynomial_basis(forecast_size, degree)
        )
    
    def _polynomial_basis(self, size: int, degree: int) -> torch.Tensor:
        """Create polynomial basis matrix."""
        t = torch.linspace(0, 1, size).unsqueeze(1)
        basis = torch.cat([t ** i for i in range(degree + 1)], dim=1)
        return basis
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        backcast_theta, forecast_theta = super().forward(x)
        
        # Apply polynomial basis
        backcast = torch.matmul(backcast_theta[:, :self.degree + 1], self.backcast_basis.t())
        forecast = torch.matmul(forecast_theta[:, :self.degree + 1], self.forecast_basis.t())
        
        return backcast, forecast


class SeasonalityBlock(NBeatsBlock):
    """Seasonality block with Fourier basis."""
    
    def __init__(
        self,
        input_size: int,
        forecast_size: int,
        num_layers: int = 4,
        layer_width: int = 256,
        dropout: float = 0.2,
        num_harmonics: int = 10
    ):
        theta_size = input_size + forecast_size
        super().__init__(input_size, theta_size, num_layers, layer_width, dropout)
        
        self.forecast_size = forecast_size
        self.num_harmonics = num_harmonics
        
        # Fourier basis
        self.register_buffer(
            'backcast_basis',
            self._fourier_basis(input_size, num_harmonics)
        )
        self.register_buffer(
            'forecast_basis',
            self._fourier_basis(forecast_size, num_harmonics)
        )
    
    def _fourier_basis(self, size: int, num_harmonics: int) -> torch.Tensor:
        """Create Fourier basis matrix."""
        t = torch.linspace(0, 1, size).unsqueeze(1)
        basis = [torch.ones(size, 1)]
        for h in range(1, num_harmonics + 1):
            basis.append(torch.sin(2 * np.pi * h * t))
            basis.append(torch.cos(2 * np.pi * h * t))
        return torch.cat(basis, dim=1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        backcast_theta, forecast_theta = super().forward(x)
        
        # Apply Fourier basis
        basis_size = 1 + 2 * self.num_harmonics
        backcast = torch.matmul(backcast_theta[:, :basis_size], self.backcast_basis.t())
        forecast = torch.matmul(forecast_theta[:, :basis_size], self.forecast_basis.t())
        
        return backcast, forecast


class NBeatsModel(nn.Module):
    """N-BEATS model with multiple stacks."""
    
    def __init__(
        self,
        input_chunk_length: int,
        output_chunk_length: int,
        num_stacks: int = 10,
        num_blocks: int = 3,
        num_layers: int = 4,
        layer_width: int = 256,
        dropout: float = 0.2,
        share_weights: bool = False
    ):
        super().__init__()
        
        self.input_chunk_length = input_chunk_length
        self.output_chunk_length = output_chunk_length
        self.num_stacks = num_stacks
        self.num_blocks = num_blocks
        
        # Create stacks
        self.stacks = nn.ModuleList()
        
        for stack_idx in range(num_stacks):
            # Alternate between trend and seasonality
            if stack_idx % 2 == 0:
                block_class = TrendBlock
            else:
                block_class = SeasonalityBlock
            
            blocks = nn.ModuleList()
            for block_idx in range(num_blocks):
                block = block_class(
                    input_size=input_chunk_length,
                    forecast_size=output_chunk_length,
                    num_layers=num_layers,
                    layer_width=layer_width,
                    dropout=dropout,
                )
                blocks.append(block)
            
            self.stacks.append(blocks)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch_size, input_chunk_length)
            
        Returns:
            Forecast of shape (batch_size, output_chunk_length)
        """
        batch_size = x.size(0)
        residuals = x
        forecast = torch.zeros(batch_size, self.output_chunk_length, device=x.device)
        
        for stack in self.stacks:
            for block in stack:
                backcast, block_forecast = block(residuals)
                residuals = residuals - backcast
                forecast = forecast + block_forecast
        
        return forecast


class NBeatsForecaster(BaseForecaster):
    """N-BEATS forecaster for time series."""
    
    def __init__(
        self,
        name: str = "nbeats",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, horizon, prediction_length, config)
        
        # N-BEATS parameters
        self.input_chunk_length = self.config.get('input_chunk_length', 168)
        self.output_chunk_length = self.config.get('output_chunk_length', 24)
        self.num_stacks = self.config.get('num_stacks', 10)
        self.num_blocks = self.config.get('num_blocks', 3)
        self.num_layers = self.config.get('num_layers', 4)
        self.layer_width = self.config.get('layer_width', 256)
        self.dropout = self.config.get('dropout', 0.2)
        self.batch_size = self.config.get('batch_size', 32)
        self.learning_rate = self.config.get('learning_rate', 0.001)
        self.epochs = self.config.get('epochs', 100)
        self.patience = self.config.get('patience', 15)
        self.device = self.config.get('device', 'auto')
        
        self.model: Optional[NBeatsModel] = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.scheduler = None
    
    def _get_device(self) -> torch.device:
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)
    
    def _create_dataloaders(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        device = self._get_device()
        
        X_tensor = torch.FloatTensor(X).to(device)
        y_tensor = torch.FloatTensor(y).to(device)
        
        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False)
        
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
    ) -> 'NBeatsForecaster':
        logger.info(f"Fitting N-BEATS for horizon {self.horizon}h")
        
        # Store feature names (N-BEATS uses univariate input)
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        else:
            self.feature_names = ['value']
        
        # Convert to numpy
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        if X_val is not None and isinstance(X_val, pd.DataFrame):
            X_val = X_val.values
        if y_val is not None and isinstance(y_val, pd.Series):
            y_val = y_val.values
        
        # N-BEATS expects 2D: (batch, input_chunk_length)
        if X.ndim == 3:
            # Take last feature (target) or average
            X = X[:, :, -1] if X.shape[2] > 1 else X[:, :, 0]
        if y.ndim == 2 and y.shape[1] != self.output_chunk_length:
            y = y[:, :self.output_chunk_length]
        
        # Create model
        self.model = NBeatsModel(
            input_chunk_length=self.input_chunk_length,
            output_chunk_length=self.output_chunk_length,
            num_stacks=self.num_stacks,
            num_blocks=self.num_blocks,
            num_layers=self.num_layers,
            layer_width=self.layer_width,
            dropout=self.dropout,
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
                loss = self.criterion(outputs, batch_y)
                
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
                        loss = self.criterion(outputs, batch_y)
                        val_loss += loss.item()
                
                val_loss /= len(val_loader)
                val_losses.append(val_loss)
                
                self.scheduler.step(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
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
        
        logger.info(f"N-BEATS fitted: best_val_loss={best_val_loss:.4f}")
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        if X.ndim == 3:
            X = X[:, :, -1] if X.shape[2] > 1 else X[:, :, 0]
        
        # Ensure correct input length
        if X.shape[1] > self.input_chunk_length:
            X = X[:, -self.input_chunk_length:]
        elif X.shape[1] < self.input_chunk_length:
            # Pad
            pad_width = self.input_chunk_length - X.shape[1]
            X = np.pad(X, ((0, 0), (pad_width, 0)), mode='edge')
        
        device = self._get_device()
        X_tensor = torch.FloatTensor(X).to(device)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_tensor)
            preds = outputs.cpu().numpy()
        
        return preds[:, :horizon]
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # N-BEATS doesn't natively support intervals
        # Use approximate method
        preds = self.predict(X, horizon, **kwargs)
        
        if 'residual_std' in self.training_history:
            std = self.training_history['residual_std'][0]
        else:
            std = 1.0
        
        from scipy import stats
        z = stats.norm.ppf(1 - alpha / 2)
        margin = z * std
        
        return preds, preds - margin, preds + margin
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'model_state': self.model.state_dict() if self.model else None,
            'model_config': {
                'input_chunk_length': self.input_chunk_length,
                'output_chunk_length': self.output_chunk_length,
                'num_stacks': self.num_stacks,
                'num_blocks': self.num_blocks,
                'num_layers': self.num_layers,
                'layer_width': self.layer_width,
                'dropout': self.dropout,
            },
            'feature_names': self.feature_names,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.feature_names = state['feature_names']
        model_config = state['model_config']
        
        self.model = NBeatsModel(**model_config).to(self._get_device())
        
        if state['model_state']:
            self.model.load_state_dict(state['model_state'])
            self.is_fitted = True
    
    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        import joblib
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
        joblib.dump(save_dict, path)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'NBeatsForecaster':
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
        
        return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick test
    np.random.seed(42)
    n_samples = 500
    input_len = 168
    output_len = 24
    
    X = np.random.randn(n_samples, input_len)
    y = np.random.randn(n_samples, output_len)
    
    split = int(n_samples * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    model = NBeatsForecaster(
        horizon=24,
        prediction_length=24,
        config={'epochs': 5, 'patience': 3, 'input_chunk_length': 168, 'output_chunk_length': 24}
    )
    model.fit(X_train, y_train, X_val, y_val)
    preds = model.predict(X_val[:5])
    print(f"Predictions shape: {preds.shape}")