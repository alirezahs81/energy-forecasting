"""
Temporal Fusion Transformer (TFT) for time series forecasting.
Based on: "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"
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


class VariableSelectionNetwork(nn.Module):
    """Variable selection network for feature selection."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_inputs: int,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_inputs = num_inputs
        
        # Flatten input
        self.flatten = nn.Flatten(start_dim=1)
        
        # Selection weights
        self.selection = nn.Sequential(
            nn.Linear(input_size * num_inputs, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_inputs),
            nn.Softmax(dim=-1)
        )
        
        # Per-variable processing
        self.var_processing = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for _ in range(num_inputs)
        ])
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input of shape (batch_size, seq_len, num_inputs, input_size)
            
        Returns:
            Tuple of (selected_features, selection_weights)
        """
        batch_size, seq_len, num_inputs, input_size = x.shape
        
        # Flatten for selection
        x_flat = x.view(batch_size, seq_len, -1)  # (batch, seq, num_inputs * input_size)
        
        # Compute selection weights
        weights = self.selection(x_flat)  # (batch, seq, num_inputs)
        
        # Process each variable
        processed = []
        for i in range(num_inputs):
            var_x = x[:, :, i, :]  # (batch, seq, input_size)
            processed.append(self.var_processing[i](var_x))
        
        processed = torch.stack(processed, dim=2)  # (batch, seq, num_inputs, hidden)
        
        # Apply selection weights
        weights = weights.unsqueeze(-1)  # (batch, seq, num_inputs, 1)
        selected = (processed * weights).sum(dim=2)  # (batch, seq, hidden)
        
        return selected, weights


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network (GRN)."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: Optional[int] = None,
        dropout: float = 0.1,
        context_size: Optional[int] = None
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size or hidden_size
        self.context_size = context_size
        
        # Main pathway
        self.fc1 = nn.Linear(input_size + (context_size or 0), hidden_size)
        self.elu = nn.ELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, self.output_size)
        self.dropout2 = nn.Dropout(dropout)
        
        # Gate
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, self.output_size),
            nn.Sigmoid()
        )
        
        # Skip connection
        self.skip = nn.Linear(input_size, self.output_size) if input_size != self.output_size else nn.Identity()
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(self.output_size)
    
    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input of shape (batch_size, seq_len, input_size)
            context: Optional context of shape (batch_size, seq_len, context_size)
        """
        # Concatenate context if provided
        if context is not None:
            x = torch.cat([x, context], dim=-1)
        
        # Main pathway
        residual = self.skip(x)
        x = self.fc1(x)
        x = self.elu(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        
        # Gate
        gate = self.gate(x)
        x = gate * x + (1 - gate) * residual
        
        # Layer norm
        x = self.layer_norm(x)
        
        return x


class TemporalFusionTransformer(nn.Module):
    """Temporal Fusion Transformer model."""
    
    def __init__(
        self,
        input_chunk_length: int,
        output_chunk_length: int,
        num_static_vars: int,
        num_historic_vars: int,
        num_future_vars: int,
        hidden_size: int = 160,
        lstm_layers: int = 2,
        num_attention_heads: int = 4,
        dropout: float = 0.1,
        quantiles: List[float] = None
    ):
        super().__init__()
        
        self.input_chunk_length = input_chunk_length
        self.output_chunk_length = output_chunk_length
        self.hidden_size = hidden_size
        self.quantiles = quantiles or [0.1, 0.5, 0.9]
        
        # Variable selection
        self.static_selection = VariableSelectionNetwork(
            1, hidden_size, num_static_vars, dropout
        )
        self.historic_selection = VariableSelectionNetwork(
            1, hidden_size, num_historic_vars, dropout
        )
        self.future_selection = VariableSelectionNetwork(
            1, hidden_size, num_future_vars, dropout
        )
        
        # Static context
        self.static_context_grn = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )
        
        # LSTM for local processing
        self.encoder_lstm = nn.LSTM(
            hidden_size, hidden_size,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0,
            batch_first=True
        )
        self.decoder_lstm = nn.LSTM(
            hidden_size, hidden_size,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention
        self.attention = nn.MultiheadAttention(
            hidden_size, num_attention_heads,
            dropout=dropout, batch_first=True
        )
        
        # Post-attention GRN
        self.post_attn_grn = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )
        
        # Output projection for each quantile
        self.output_projections = nn.ModuleList([
            nn.Linear(hidden_size, output_chunk_length)
            for _ in self.quantiles
        ])
    
    def forward(
        self,
        static_vars: torch.Tensor,
        historic_vars: torch.Tensor,
        future_vars: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            static_vars: (batch, num_static_vars, 1) or (batch, num_static_vars)
            historic_vars: (batch, input_chunk_length, num_historic_vars, 1) or (batch, input_chunk_length, num_historic_vars)
            future_vars: (batch, output_chunk_length, num_future_vars, 1) or (batch, output_chunk_length, num_future_vars)
        """
        batch_size = historic_vars.size(0)
        
        # Ensure 4D for variable selection
        if static_vars.dim() == 2:
            static_vars = static_vars.unsqueeze(-1)
        if historic_vars.dim() == 3:
            historic_vars = historic_vars.unsqueeze(-1)
        if future_vars.dim() == 3:
            future_vars = future_vars.unsqueeze(-1)
        
        # Variable selection
        static_selected, static_weights = self.static_selection(static_vars.unsqueeze(1))
        historic_selected, historic_weights = self.historic_selection(historic_vars)
        future_selected, future_weights = self.future_selection(future_vars)
        
        # Static context
        static_context = self.static_context_grn(static_selected.squeeze(1))
        
        # Encoder LSTM
        encoder_out, (h_n, c_n) = self.encoder_lstm(historic_selected)
        
        # Decoder LSTM with static context
        decoder_input = future_selected
        decoder_out, _ = self.decoder_lstm(decoder_input, (h_n, c_n))
        
        # Attention
        attn_out, attn_weights = self.attention(
            decoder_out, encoder_out, encoder_out
        )
        
        # Post-attention GRN
        combined = decoder_out + attn_out
        output = self.post_attn_grn(combined, static_context.unsqueeze(1))
        
        # Output for each quantile
        predictions = {}
        for i, q in enumerate(self.quantiles):
            predictions[f'q{q}'] = self.output_projections[i](output)
        
        return {
            'predictions': predictions,
            'attention_weights': attn_weights,
            'static_weights': static_weights,
            'historic_weights': historic_weights,
            'future_weights': future_weights,
        }


class TFTForecaster(BaseForecaster):
    """Temporal Fusion Transformer forecaster."""
    
    def __init__(
        self,
        name: str = "tft",
        horizon: int = 24,
        prediction_length: int = 24,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name, horizon, prediction_length, config)
        
        # TFT parameters
        self.input_chunk_length = self.config.get('input_chunk_length', 168)
        self.output_chunk_length = self.config.get('output_chunk_length', 24)
        self.hidden_size = self.config.get('hidden_size', 160)
        self.lstm_layers = self.config.get('lstm_layers', 2)
        self.num_attention_heads = self.config.get('num_attention_heads', 4)
        self.dropout = self.config.get('dropout', 0.1)
        self.batch_size = self.config.get('batch_size', 64)
        self.learning_rate = self.config.get('learning_rate', 0.001)
        self.epochs = self.config.get('epochs', 100)
        self.patience = self.config.get('patience', 15)
        self.device = self.config.get('device', 'auto')
        self.quantiles = self.config.get('quantiles', [0.1, 0.5, 0.9])
        
        # Data structure
        self.num_static_vars = 0
        self.num_historic_vars = 0
        self.num_future_vars = 0
        self.static_var_names: List[str] = []
        self.historic_var_names: List[str] = []
        self.future_var_names: List[str] = []
        
        self.model: Optional[TemporalFusionTransformer] = None
        self.optimizer = None
        self.criterion = nn.MSELoss()  # Will use quantile loss for training
        self.scheduler = None
    
    def _quantile_loss(self, pred: torch.Tensor, target: torch.Tensor, quantile: float) -> torch.Tensor:
        """Quantile loss function."""
        error = target - pred
        return torch.mean(torch.max(quantile * error, (quantile - 1) * error))
    
    def _get_device(self) -> torch.device:
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)
    
    def _prepare_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        static_cols: List[str] = None,
        historic_cols: List[str] = None,
        future_cols: List[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare data for TFT (split into static, historic, future)."""
        # For simplicity, assume all features are historic
        # In practice, you'd separate known future (calendar, weather forecast) from historic
        
        n_samples = X.shape[0]
        
        # Static: mean/std of each feature over input window
        if X.ndim == 3:
            static = np.concatenate([
                X.mean(axis=1),
                X.std(axis=1)
            ], axis=1)  # (batch, 2 * n_features)
            self.num_static_vars = static.shape[1]
            self.static_var_names = [f'static_{i}' for i in range(self.num_static_vars)]
            
            historic = X  # (batch, input_len, n_features)
            self.num_historic_vars = historic.shape[2]
            self.historic_var_names = [f'historic_{i}' for i in range(self.num_historic_vars)]
            
            # Future: last known values repeated (simplified)
            future = np.repeat(X[:, -1:, :], self.output_chunk_length, axis=1)
            self.num_future_vars = future.shape[2]
            self.future_var_names = [f'future_{i}' for i in range(self.num_future_vars)]
            
            return static, historic, future, y
        
        else:
            # 2D case - treat as single feature
            static = np.column_stack([X.mean(axis=1), X.std(axis=1)])
            historic = X[:, :, np.newaxis]
            future = np.repeat(X[:, -1:, np.newaxis], self.output_chunk_length, axis=1)
            return static, historic, future, y
    
    def _create_dataloaders(
        self,
        static: np.ndarray,
        historic: np.ndarray,
        future: np.ndarray,
        y: np.ndarray,
        val_data: Optional[Tuple] = None
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        device = self._get_device()
        
        static_t = torch.FloatTensor(static).to(device)
        historic_t = torch.FloatTensor(historic).to(device)
        future_t = torch.FloatTensor(future).to(device)
        y_t = torch.FloatTensor(y).to(device)
        
        train_dataset = TensorDataset(static_t, historic_t, future_t, y_t)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False)
        
        val_loader = None
        if val_data:
            val_static, val_historic, val_future, val_y = val_data
            val_static_t = torch.FloatTensor(val_static).to(device)
            val_historic_t = torch.FloatTensor(val_historic).to(device)
            val_future_t = torch.FloatTensor(val_future).to(device)
            val_y_t = torch.FloatTensor(val_y).to(device)
            
            val_dataset = TensorDataset(val_static_t, val_historic_t, val_future_t, val_y_t)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, val_loader
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_val: Optional[Union[np.ndarray, pd.Series]] = None,
        **kwargs
    ) -> 'TFTForecaster':
        logger.info(f"Fitting TFT for horizon {self.horizon}h")
        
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
        
        # Prepare data
        train_static, train_historic, train_future, train_y = self._prepare_data(X, y)
        val_data = None
        if X_val is not None and y_val is not None:
            val_data = self._prepare_data(X_val, y_val)
        
        # Create model
        self.model = TemporalFusionTransformer(
            input_chunk_length=self.input_chunk_length,
            output_chunk_length=self.output_chunk_length,
            num_static_vars=self.num_static_vars,
            num_historic_vars=self.num_historic_vars,
            num_future_vars=self.num_future_vars,
            hidden_size=self.hidden_size,
            lstm_layers=self.lstm_layers,
            num_attention_heads=self.num_attention_heads,
            dropout=self.dropout,
            quantiles=self.quantiles,
        ).to(self._get_device())
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5, verbose=True
        )
        
        # Data loaders
        train_loader, val_loader = self._create_dataloaders(
            train_static, train_historic, train_future, train_y, val_data
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            
            for static_b, historic_b, future_b, y_b in train_loader:
                self.optimizer.zero_grad()
                
                outputs = self.model(static_b, historic_b, future_b)
                
                # Quantile loss for median (0.5)
                loss = self._quantile_loss(
                    outputs['predictions']['q0.5'],
                    y_b,
                    0.5
                )
                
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
                    for static_b, historic_b, future_b, y_b in val_loader:
                        outputs = self.model(static_b, historic_b, future_b)
                        loss = self._quantile_loss(
                            outputs['predictions']['q0.5'],
                            y_b,
                            0.5
                        )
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
        
        logger.info(f"TFT fitted: best_val_loss={best_val_loss:.4f}")
        return self
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        quantile: float = 0.5,
        **kwargs
    ) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        horizon = horizon or self.horizon
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Prepare data
        static, historic, future, _ = self._prepare_data(X, np.zeros((len(X), horizon)))
        
        device = self._get_device()
        static_t = torch.FloatTensor(static).to(device)
        historic_t = torch.FloatTensor(historic).to(device)
        future_t = torch.FloatTensor(future).to(device)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(static_t, historic_t, future_t)
            preds = outputs['predictions'][f'q{quantile}'].cpu().numpy()
        
        return preds[:, :horizon]
    
    def predict_with_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: Optional[int] = None,
        alpha: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict with quantile-based intervals."""
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        
        # Ensure quantiles are available
        if lower_q not in self.quantiles or upper_q not in self.quantiles:
            # Use closest available
            lower_q = min(self.quantiles, key=lambda q: abs(q - lower_q))
            upper_q = min(self.quantiles, key=lambda q: abs(q - upper_q))
        
        median = self.predict(X, horizon, quantile=0.5, **kwargs)
        lower = self.predict(X, horizon, quantile=lower_q, **kwargs)
        upper = self.predict(X, horizon, quantile=upper_q, **kwargs)
        
        return median, lower, upper
    
    def _get_model_state(self) -> Dict[str, Any]:
        return {
            'model_state': self.model.state_dict() if self.model else None,
            'model_config': {
                'input_chunk_length': self.input_chunk_length,
                'output_chunk_length': self.output_chunk_length,
                'num_static_vars': self.num_static_vars,
                'num_historic_vars': self.num_historic_vars,
                'num_future_vars': self.num_future_vars,
                'hidden_size': self.hidden_size,
                'lstm_layers': self.lstm_layers,
                'num_attention_heads': self.num_attention_heads,
                'dropout': self.dropout,
                'quantiles': self.quantiles,
            },
            'feature_names': self.feature_names,
            'static_var_names': self.static_var_names,
            'historic_var_names': self.historic_var_names,
            'future_var_names': self.future_var_names,
        }
    
    def _set_model_state(self, state: Dict[str, Any]):
        self.feature_names = state['feature_names']
        self.static_var_names = state['static_var_names']
        self.historic_var_names = state['historic_var_names']
        self.future_var_names = state['future_var_names']
        
        model_config = state['model_config']
        self.num_static_vars = model_config['num_static_vars']
        self.num_historic_vars = model_config['num_historic_vars']
        self.num_future_vars = model_config['num_future_vars']
        
        self.model = TemporalFusionTransformer(**model_config).to(self._get_device())
        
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
    def load(cls, path: Union[str, Path]) -> 'TFTForecaster':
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
    n_samples = 200
    input_len = 168
    n_features = 10
    output_len = 24
    
    X = np.random.randn(n_samples, input_len, n_features)
    y = np.random.randn(n_samples, output_len)
    
    split = int(n_samples * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    model = TFTForecaster(
        horizon=24,
        prediction_length=24,
        config={'epochs': 3, 'patience': 2, 'input_chunk_length': 168, 'output_chunk_length': 24}
    )
    model.fit(X_train, y_train, X_val, y_val)
    preds = model.predict(X_val[:5])
    print(f"Predictions shape: {preds.shape}")