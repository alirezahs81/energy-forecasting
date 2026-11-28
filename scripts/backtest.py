#!/usr/bin/env python
"""
Run backtesting for energy forecasting models.
"""
import os
import sys
import logging
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_forecasting.config import get_config, ConfigManager
from energy_forecasting.utils.logging import setup_logging
from energy_forecasting.data.loader import UCIHouseholdLoader
from energy_forecasting.data.weather import WeatherFetcher
from energy_forecasting.data.features import FeatureEngineer
from energy_forecasting.evaluation.backtest import run_backtest, Backtester
from energy_forecasting.models.classical import (
    ProphetForecaster, ARIMAForecaster
)
from energy_forecasting.models.ml import (
    LightGBMForecaster, XGBoostForecaster, CatBoostForecaster
)
from energy_forecasting.models.dl import (
    LSTMForecaster, NBeatsForecaster, TFTForecaster
)

logger = logging.getLogger(__name__)


def load_model(model_path: Path):
    """Load a trained model."""
    import joblib
    return joblib.load(model_path)


def load_models(model_dir: Path, model_names: list = None) -> dict:
    """Load models from directory."""
    models = {}
    
    for model_file in model_dir.glob("*.joblib"):
        name = model_file.stem
        if model_names and name not in model_names:
            continue
        try:
            model = load_model(model_file)
            models[name] = model
            logger.info(f"Loaded model: {name}")
        except Exception as e:
            logger.warning(f"Failed to load {name}: {e}")
    
    if not models:
        logger.warning("No trained models found. Creating default models for backtest...")
        models = create_default_models()
    
    return models


def create_default_models() -> dict:
    """Create default models for backtesting without trained weights."""
    logger.info("Creating default models for backtesting...")
    
    models = {
        'prophet': ProphetForecaster(horizon=24),
        'arima': ARIMAForecaster(horizon=24),
        'lightgbm': LightGBMForecaster(horizon=24),
        'xgboost': XGBoostForecaster(horizon=24),
        'catboost': CatBoostForecaster(horizon=24),
    }
    
    return models


def prepare_data(config) -> tuple:
    """Load and prepare all data for backtesting."""
    logger.info("Loading data for backtesting...")
    
    # Load energy data
    loader = UCIHouseholdLoader(config.data)
    train_df, val_df, test_df = loader.run_pipeline()
    
    # Combine all data
    all_df = pd.concat([train_df, val_df, test_df]).sort_index()
    
    # Fetch weather
    fetcher = WeatherFetcher(config.data.weather)
    weather = fetcher.fetch_for_data_range(all_df.index)
    weather_aligned = fetcher.align_with_data(weather, all_df)
    
    # Feature engineering
    engineer = FeatureEngineer(config.data.features)
    target_col = config.data.target_column
    
    all_feat = engineer.create_features(all_df, target_col, weather_aligned)
    feature_cols = engineer.get_feature_columns(all_feat, target_col)
    
    return all_feat, feature_cols, target_col, all_df.index


def run_backtest_analysis(
    models: dict,
    data: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    config,
    output_dir: Path
):
    """Run backtest and save results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X = data[feature_cols].values
    y = data[target_col].values
    
    # Backtest parameters
    initial_train_size = config.backtest.get('initial_train_size', len(data) // 2)
    step_size = config.backtest.get('step_size', config.data.horizons[0])
    forecast_horizon = config.backtest.get('forecast_horizon', config.data.horizons[0])
    
    logger.info(f"Running backtest:")
    logger.info(f"  Initial train size: {initial_train_size}")
    logger.info(f"  Step size: {step_size}")
    logger.info(f"  Forecast horizon: {forecast_horizon}")
    
    # Run backtest
    results = run_backtest(
        models=models,
        X=X,
        y=y,
        initial_train_size=initial_train_size,
        step_size=step_size,
        forecast_horizon=forecast_horizon,
        metrics=config.evaluation.metrics,
        n_jobs=1,
        verbose=True
    )
    
    # Save results
    save_backtest_results(results, output_dir)
    
    # Create summary
    create_backtest_summary(results, output_dir)
    
    return results


def save_backtest_results(results: dict, output_dir: Path):
    """Save backtest results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, df in results.items():
        if not df.empty:
            # Save detailed results
            df.to_csv(output_dir / f"backtest_{name}_detailed.csv", index=False)
            
            # Save summary
            summary = df.describe()
            summary.to_csv(output_dir / f"backtest_{name}_summary.csv")
    
    logger.info(f"Backtest results saved to {output_dir}")


def create_backtest_summary(results: dict, output_dir: Path):
    """Create summary report."""
    output_dir = Path(output_dir)
    
    summary_rows = []
    
    for name, df in results.items():
        if df.empty:
            continue
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        row = {'model': name, 'n_steps': len(df)}
        
        for col in numeric_cols:
            if col not in ['step', 'train_start', 'train_end', 'test_start', 'test_end', 'train_size', 'test_size']:
                row[f'{col}_mean'] = df[col].mean()
                row[f'{col}_std'] = df[col].std()
                row[f'{col}_min'] = df[col].min()
                row[f'{col}_max'] = df[col].max()
        
        summary_rows.append(row)
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "backtest_summary.csv", index=False)
    
    # Print summary
    print("\n" + "="*80)
    print("BACKTEST SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))
    
    logger.info("Backtest summary created")


def plot_backtest_results(results: dict, output_dir: Path):
    """Create backtest plots."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.warning("Matplotlib/Seaborn not installed, skipping plots")
        return
    
    output_dir = Path(output_dir) / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Metric evolution over time
    for name, df in results.items():
        if df.empty:
            continue
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Backtest Results: {name}')
        
        metrics = ['mae', 'rmse', 'mape', 'r2']
        
        for ax, metric in zip(axes.flat, metrics):
            if metric in df.columns:
                ax.plot(df['step'], df[metric], marker='o', markersize=3)
                ax.set_title(metric.upper())
                ax.set_xlabel('Step')
                ax.set_ylabel(metric)
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / f"backtest_{name}_metrics.png", dpi=150)
        plt.close()
    
    # Model comparison at final step
    if len(results) > 1:
        plt.figure(figsize=(10, 6))
        
        final_metrics = {}
        for name, df in results.items():
            if not df.empty:
                last_row = df.iloc[-1]
                final_metrics[name] = {m: last_row.get(m, np.nan) for m in ['mae', 'rmse', 'mape', 'r2']}
        
        if final_metrics:
            comp_df = pd.DataFrame(final_metrics).T
            comp_df.plot(kind='bar', subplots=True, layout=(2, 2), figsize=(15, 10))
            plt.suptitle('Final Step Model Comparison')
            plt.tight_layout()
            plt.savefig(output_dir / "backtest_comparison.png", dpi=150)
            plt.close()
    
    logger.info(f"Backtest plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run backtesting for energy forecasting models")
    parser.add_argument(
        "--config", "-c",
        default="configs/base.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--model-dir", "-m",
        default="models/registry",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="reports/backtest",
        help="Output directory for results"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Specific models to backtest"
    )
    parser.add_argument(
        "--initial-train-size",
        type=int,
        help="Initial training size (default: half data)"
    )
    parser.add_argument(
        "--step-size",
        type=int,
        help="Step size between backtest iterations"
    )
    parser.add_argument(
        "--forecast-horizon", "-H",
        type=int,
        default=24,
        help="Forecast horizon"
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generate plots"
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level"
    )
    
    args = parser.parse_args()
    
    os.environ["CONFIG_PATH"] = args.config
    config = ConfigManager().config
    
    # Override backtest config if provided
    if args.initial_train_size:
        config.backtest = config.backtest or {}
        config.backtest['initial_train_size'] = args.initial_train_size
    if args.step_size:
        config.backtest = config.backtest or {}
        config.backtest['step_size'] = args.step_size
    if args.forecast_horizon:
        config.backtest = config.backtest or {}
        config.backtest['forecast_horizon'] = args.forecast_horizon
    
    setup_logging(level=args.log_level)
    
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Running backtest with models from {model_dir}")
    
    # Load models
    models = load_models(model_dir, args.models)
    
    if not models:
        logger.error("No models available for backtesting!")
        return
    
    # Prepare data
    data, feature_cols, target_col, timestamps = prepare_data(config)
    
    # Run backtest
    results = run_backtest_analysis(
        models, data, feature_cols, target_col, config, output_dir
    )
    
    # Generate plots
    if args.plots:
        logger.info("Generating plots...")
        plot_backtest_results(results, output_dir)
    
    logger.info("Backtesting completed!")


if __name__ == "__main__":
    main()