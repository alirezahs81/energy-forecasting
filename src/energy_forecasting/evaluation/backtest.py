"""
Backtesting framework for time series models.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Callable, Tuple
import logging
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from energy_forecasting.models.base import BaseForecaster
from energy_forecasting.evaluation.metrics import evaluate_predictions

logger = logging.getLogger(__name__)


class Backtester:
    """
    Walk-forward backtesting for time series models.
    Supports multiple models, horizons, and evaluation metrics.
    """
    
    def __init__(
        self,
        models: Dict[str, BaseForecaster],
        initial_train_size: int,
        step_size: int,
        forecast_horizon: int = 24,
        min_train_size: Optional[int] = None,
        expanding_window: bool = True,
        gap: int = 0,
        metrics: Optional[List[str]] = None,
        n_jobs: int = 1,
        verbose: bool = True
    ):
        self.models = models
        self.initial_train_size = initial_train_size
        self.step_size = step_size
        self.forecast_horizon = forecast_horizon
        self.min_train_size = min_train_size or initial_train_size // 2
        self.expanding_window = expanding_window
        self.gap = gap
        self.metrics = metrics or ['mae', 'mse', 'rmse', 'mape', 'r2']
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        # Results storage
        self.results: Dict[str, List[Dict]] = {name: [] for name in models.keys()}
        self.predictions: Dict[str, List[np.ndarray]] = {name: [] for name in models.keys()}
        self.targets: List[np.ndarray] = []
        self.timestamps: List[pd.DatetimeIndex] = []
        self.train_indices: List[np.ndarray] = []
        self.test_indices: List[np.ndarray] = []
    
    def run(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        timestamps: Optional[pd.DatetimeIndex] = None,
        refit: bool = True,
        fit_params: Optional[Dict] = None,
        predict_params: Optional[Dict] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Run backtest.
        
        Args:
            X: Features
            y: Target
            timestamps: Optional timestamps for results
            refit: Whether to refit model at each step
            fit_params: Additional fit parameters
            predict_params: Additional predict parameters
        
        Returns:
            Dictionary mapping model names to results DataFrames
        """
        if fit_params is None:
            fit_params = {}
        if predict_params is None:
            predict_params = {}
        
        n_samples = len(X)
        
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X
        
        if isinstance(y, pd.Series):
            y_array = y.values
        else:
            y_array = y
        
        if timestamps is None:
            timestamps = pd.RangeIndex(n_samples)
        
        # Generate split points
        split_points = self._generate_split_points(n_samples)
        
        logger.info(f"Running backtest with {len(split_points)} steps")
        
        if self.n_jobs > 1:
            return self._run_parallel(
                X_array, y_array, timestamps, split_points,
                refit, fit_params, predict_params
            )
        else:
            return self._run_sequential(
                X_array, y_array, timestamps, split_points,
                refit, fit_params, predict_params
            )
    
    def _generate_split_points(self, n_samples: int) -> List[Tuple[int, int, int]]:
        """Generate train/test split points."""
        points = []
        
        train_end = self.initial_train_size
        
        while True:
            test_start = train_end + self.gap
            test_end = min(test_start + self.forecast_horizon, n_samples)
            
            if test_start >= n_samples or test_end <= test_start:
                break
            
            if self.expanding_window:
                train_start = 0
            else:
                train_start = max(0, train_end - self.min_train_size)
            
            points.append((train_start, train_end, test_start, test_end))
            
            train_end = test_start + self.step_size
            if train_end >= n_samples:
                break
        
        return points
    
    def _run_sequential(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: pd.DatetimeIndex,
        split_points: List[Tuple],
        refit: bool,
        fit_params: Dict,
        predict_params: Dict
    ) -> Dict[str, pd.DataFrame]:
        """Run backtest sequentially."""
        # Clone models for each model
        model_instances = {name: deepcopy(model) for name, model in self.models.items()}
        
        for step, (train_start, train_end, test_start, test_end) in enumerate(tqdm(split_points, disable=not self.verbose)):
            X_train, y_train = X[train_start:train_end], y[train_start:train_end]
            X_test, y_test = X[test_start:test_end], y[test_start:test_end]
            ts_test = timestamps[test_start:test_end]
            
            # Store indices and targets
            self.train_indices.append(np.arange(train_start, train_end))
            self.test_indices.append(np.arange(test_start, test_end))
            self.targets.append(y_test)
            self.timestamps.append(ts_test)
            
            # Train and predict for each model
            for name, model in model_instances.items():
                if refit or step == 0:
                    try:
                        model.fit(X_train, y_train, **fit_params)
                    except Exception as e:
                        logger.error(f"Model {name} fit failed at step {step}: {e}")
                        continue
                
                try:
                    y_pred = model.predict(X_test, **predict_params)
                    self.predictions[name].append(y_pred)
                    
                    # Evaluate
                    metrics = evaluate_predictions(y_test, y_pred, self.metrics)
                    metrics.update({
                        'step': step,
                        'train_start': train_start,
                        'train_end': train_end,
                        'test_start': test_start,
                        'test_end': test_end,
                        'train_size': train_end - train_start,
                        'test_size': test_end - test_start,
                    })
                    self.results[name].append(metrics)
                    
                except Exception as e:
                    logger.error(f"Model {name} predict failed at step {step}: {e}")
        
        return self._compile_results()
    
    def _run_parallel(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: pd.DatetimeIndex,
        split_points: List[Tuple],
        refit: bool,
        fit_params: Dict,
        predict_params: Dict
    ) -> Dict[str, pd.DataFrame]:
        """Run backtest in parallel (across steps)."""
        # For parallel, we need to refit at each step anyway
        # So parallelize across models
        pass  # Use sequential for now
    
    def _compile_results(self) -> Dict[str, pd.DataFrame]:
        """Compile results into DataFrames."""
        compiled = {}
        
        for name in self.models.keys():
            if self.results[name]:
                df = pd.DataFrame(self.results[name])
                compiled[name] = df
            else:
                compiled[name] = pd.DataFrame()
        
        return compiled
    
    def get_summary(self) -> pd.DataFrame:
        """Get summary statistics across all steps."""
        summaries = []
        
        for name in self.models.keys():
            if not self.results[name]:
                continue
            
            df = pd.DataFrame(self.results[name])
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            summary = {'model': name}
            for col in numeric_cols:
                if col not in ['step', 'train_start', 'train_end', 'test_start', 'test_end', 'train_size', 'test_size']:
                    summary[f'{col}_mean'] = df[col].mean()
                    summary[f'{col}_std'] = df[col].std()
                    summary[f'{col}_min'] = df[col].min()
                    summary[f'{col}_max'] = df[col].max()
            
            summary['n_steps'] = len(df)
            summaries.append(summary)
        
        return pd.DataFrame(summaries)
    
    def get_predictions(self, model_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Get concatenated predictions and targets for a model."""
        if model_name not in self.predictions:
            raise ValueError(f"Model {model_name} not found")
        
        preds = np.concatenate(self.predictions[model_name])
        targets = np.concatenate(self.targets)
        
        return preds, targets
    
    def plot_predictions(
        self,
        model_name: str,
        steps: Optional[int] = None,
        figsize: Tuple[int, int] = (15, 6)
    ):
        """Plot predictions vs actuals."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("Matplotlib not installed")
            return
        
        preds, targets = self.get_predictions(model_name)
        
        if steps:
            preds = preds[:steps]
            targets = targets[:steps]
        
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        # Predictions vs Actuals
        axes[0].plot(targets, label='Actual', alpha=0.7)
        axes[0].plot(preds, label='Predicted', alpha=0.7)
        axes[0].set_ylabel('Value')
        axes[0].legend()
        axes[0].set_title(f'{model_name} - Predictions vs Actuals')
        
        # Residuals
        residuals = targets - preds
        axes[1].plot(residuals, label='Residuals', color='red', alpha=0.7)
        axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1].set_ylabel('Residual')
        axes[1].set_xlabel('Step')
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()


def run_backtest(
    models: Dict[str, BaseForecaster],
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    timestamps: Optional[pd.DatetimeIndex] = None,
    initial_train_size: int = 1000,
    step_size: int = 168,
    forecast_horizon: int = 24,
    **kwargs
) -> Dict[str, pd.DataFrame]:
    """Convenience function to run backtest."""
    backtester = Backtester(
        models=models,
        initial_train_size=initial_train_size,
        step_size=step_size,
        forecast_horizon=forecast_horizon,
        **kwargs
    )
    return backtester.run(X, y, timestamps)


class RollingForecastOrigin:
    """
    Rolling forecast origin evaluation (similar to M4 competition).
    """
    
    def __init__(
        self,
        model: BaseForecaster,
        n_origins: int = 10,
        forecast_horizon: int = 24,
        step_size: int = 24
    ):
        self.model = model
        self.n_origins = n_origins
        self.forecast_horizon = forecast_horizon
        self.step_size = step_size
    
    def evaluate(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series]
    ) -> Dict[str, Any]:
        """Evaluate model at multiple forecast origins."""
        n_samples = len(X)
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        origins = []
        all_predictions = []
        all_targets = []
        
        for i in range(self.n_origins):
            origin = n_samples - (i + 1) * self.step_size - self.forecast_horizon
            
            if origin < self.forecast_horizon:
                break
            
            X_train = X[:origin]
            y_train = y[:origin]
            X_test = X[origin:origin + self.forecast_horizon]
            y_test = y[origin:origin + self.forecast_horizon]
            
            # Fit and predict
            model_copy = deepcopy(self.model)
            model_copy.fit(X_train, y_train)
            y_pred = model_copy.predict(X_test)
            
            origins.append(origin)
            all_predictions.append(y_pred)
            all_targets.append(y_test)
        
        # Concatenate
        predictions = np.concatenate(all_predictions)
        targets = np.concatenate(all_targets)
        
        # Overall metrics
        from energy_forecasting.evaluation.metrics import evaluate_predictions
        metrics = evaluate_predictions(targets, predictions)
        
        return {
            'metrics': metrics,
            'origins': origins,
            'predictions': predictions,
            'targets': targets,
            'n_origins': len(origins)
        }


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Test with dummy model
    class DummyModel(BaseForecaster):
        def __init__(self, name, bias=0):
            super().__init__(name, horizon=1)
            self.bias = bias
        
        def fit(self, X, y, **kwargs):
            self.is_fitted = True
            return self
        
        def predict(self, X, **kwargs):
            return np.ones(len(X)) * (10 + self.bias + np.random.randn() * 0.1)
        
        def predict_with_interval(self, X, **kwargs):
            pred = self.predict(X)
            return pred, pred - 1, pred + 1
        
        def _get_model_state(self): return {'bias': self.bias}
        def _set_model_state(self, state): self.bias = state['bias']
    
    np.random.seed(42)
    n = 2000
    X = np.random.randn(n, 5)
    y = 10 + np.random.randn(n) * 0.5
    timestamps = pd.date_range('2020-01-01', periods=n, freq='1H')
    
    models = {
        'model_a': DummyModel('model_a', bias=0),
        'model_b': DummyModel('model_b', bias=0.2),
    }
    
    backtester = Backtester(
        models=models,
        initial_train_size=1000,
        step_size=168,
        forecast_horizon=24,
        verbose=True
    )
    
    results = backtester.run(X, y, timestamps)
    
    print("\nSummary:")
    print(backtester.get_summary())