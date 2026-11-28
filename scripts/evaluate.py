#!/usr/bin/env python
"""
Evaluate trained energy forecasting models.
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
from energy_forecasting.data.preprocessing import TimeSeriesPreprocessor
from energy_forecasting.evaluation.metrics import (
    evaluate_predictions, evaluate_by_horizon, diebold_mariano_test
)
from energy_forecasting.evaluation.backtest import run_backtest
from energy_forecasting.evaluation.drift import (
    PSIDriftDetector, check_all_drift
)

logger = logging.getLogger(__name__)


def load_model(model_path: Path):
    """Load a trained model."""
    import joblib
    return joblib.load(model_path)


def load_models(model_dir: Path) -> dict:
    """Load all models from directory."""
    models = {}
    
    for model_file in model_dir.glob("*.joblib"):
        name = model_file.stem
        try:
            model = load_model(model_file)
            models[name] = model
            logger.info(f"Loaded model: {name}")
        except Exception as e:
            logger.warning(f"Failed to load {name}: {e}")
    
    return models


def load_data_and_features(config) -> tuple:
    """Load test data and create features."""
    # Load energy data
    loader = UCIHouseholdLoader(config.data)
    train_df, val_df, test_df = loader.run_pipeline()
    
    # Fetch weather
    fetcher = WeatherFetcher(config.data.weather)
    weather = fetcher.fetch_for_data_range(
        pd.DatetimeIndex.union(train_df.index, val_df.index).union(test_df.index)
    )
    
    weather_splits = {
        'train': fetcher.align_with_data(weather, train_df),
        'val': fetcher.align_with_data(weather, val_df),
        'test': fetcher.align_with_data(weather, test_df),
    }
    
    # Feature engineering
    engineer = FeatureEngineer(config.data.features)
    target_col = config.data.target_column
    
    test_feat = engineer.create_features(test_df, target_col, weather_splits['test'])
    
    feature_cols = engineer.get_feature_columns(test_feat, target_col)
    
    return test_feat, feature_cols, target_col, test_df.index


def evaluate_single_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    horizon: int,
    include_intervals: bool = False,
    alpha: float = 0.05
) -> dict:
    """Evaluate a single model."""
    try:
        if include_intervals:
            y_pred, lower, upper = model.predict_with_interval(
                X, horizon=horizon, alpha=alpha
            )
        else:
            y_pred = model.predict(X, horizon=horizon)
            lower, upper = None, None
        
        metrics = evaluate_predictions(y, y_pred)
        
        if include_intervals:
            from energy_forecasting.evaluation.metrics import evaluate_intervals
            interval_metrics = evaluate_intervals(y, lower, upper, alpha)
            metrics.update({f'interval_{k}': v for k, v in interval_metrics.items()})
        
        return {
            'status': 'success',
            'metrics': metrics,
            'n_samples': len(y)
        }
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return {
            'status': 'failed',
            'error': str(e)
        }


def compare_models_dm(
    models: dict,
    X: np.ndarray,
    y: np.ndarray,
    horizon: int
) -> pd.DataFrame:
    """Compare models using Diebold-Mariano test."""
    results = {}
    
    for name, model in models.items():
        try:
            y_pred = model.predict(X, horizon=horizon)
            results[name] = y_pred
        except Exception as e:
            logger.warning(f"Model {name} failed: {e}")
            results[name] = None
    
    # Pairwise DM tests
    model_names = list(results.keys())
    n = len(model_names)
    
    dm_matrix = pd.DataFrame(
        np.nan, index=model_names, columns=model_names
    )
    p_matrix = pd.DataFrame(
        np.nan, index=model_names, columns=model_names
    )
    
    for i, name1 in enumerate(model_names):
        for j, name2 in enumerate(model_names):
            if i < j and results[name1] is not None and results[name2] is not None:
                stat, p = diebold_mariano_test(y, results[name1], results[name2])
                dm_matrix.loc[name1, name2] = stat
                dm_matrix.loc[name2, name1] = -stat
                p_matrix.loc[name1, name2] = p
                p_matrix.loc[name2, name1] = p
    
    return dm_matrix, p_matrix


def detect_drift(
    train_data: np.ndarray,
    test_data: np.ndarray,
    feature_names: list
) -> dict:
    """Detect data drift between train and test."""
    detectors = {
        'psi': PSIDriftDetector(threshold=0.1),
        'ks': None,  # Use from drift module
        'js': None,
    }
    
    # We'll use the check_all_drift function
    from energy_forecasting.evaluation.drift import create_drift_detectors
    
    drift_detectors = create_drift_detectors(train_data, feature_names)
    drift_results = check_all_drift(drift_detectors, test_data, feature_names)
    
    return drift_results


def save_evaluation_results(
    results: dict,
    output_dir: Path
):
    """Save evaluation results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Summary
    summary = {}
    for name, result in results.items():
        if result.get('status') == 'success':
            summary[name] = result['metrics']
        else:
            summary[name] = {'error': result.get('error')}
    
    with open(output_dir / "evaluation_summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # Detailed
    with open(output_dir / "evaluation_detailed.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Evaluation results saved to {output_dir}")


def create_evaluation_plots(
    results: dict,
    output_dir: Path
):
    """Create evaluation plots."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.warning("Matplotlib/Seaborn not installed, skipping plots")
        return
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Metric comparison bar plot
    metrics_to_plot = ['mae', 'rmse', 'mape', 'r2']
    
    for metric in metrics_to_plot:
        plt.figure(figsize=(10, 6))
        
        model_names = []
        values = []
        for name, result in results.items():
            if result.get('status') == 'success' and metric in result.get('metrics', {}):
                model_names.append(name)
                values.append(result['metrics'][metric])
        
        if model_names:
            plt.bar(model_names, values)
            plt.title(f'Model Comparison - {metric.upper()}')
            plt.ylabel(metric.upper())
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(output_dir / f"comparison_{metric}.png", dpi=150)
            plt.close()
    
    logger.info(f"Plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate energy forecasting models")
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
        default="reports/evaluation",
        help="Output directory for results"
    )
    parser.add_argument(
        "--horizon", "-H",
        type=int,
        default=24,
        help="Forecast horizon to evaluate"
    )
    parser.add_argument(
        "--intervals",
        action="store_true",
        help="Include prediction intervals in evaluation"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for intervals"
    )
    parser.add_argument(
        "--dm-test",
        action="store_true",
        help="Run Diebold-Mariano test"
    )
    parser.add_argument(
        "--drift-check",
        action="store_true",
        help="Check for data drift"
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generate evaluation plots"
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level"
    )
    
    args = parser.parse_args()
    
    # Load config
    os.environ["CONFIG_PATH"] = args.config
    config = ConfigManager().config
    
    setup_logging(level=args.log_level)
    
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Evaluating models from {model_dir}")
    logger.info(f"Horizon: {args.horizon}h")
    
    # Load models
    models = load_models(model_dir)
    
    if not models:
        logger.error("No models loaded!")
        return
    
    # Load test data
    test_feat, feature_cols, target_col, timestamps = load_data_and_features(config)
    
    X_test = test_feat[feature_cols].values
    y_test = test_feat[target_col].values
    
    logger.info(f"Test data: {len(X_test)} samples, {len(feature_cols)} features")
    
    # Evaluate each model
    results = {}
    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        result = evaluate_single_model(
            model, X_test, y_test, args.horizon,
            include_intervals=args.intervals,
            alpha=args.alpha
        )
        results[name] = result
    
    # DM test
    if args.dm_test:
        logger.info("Running Diebold-Mariano test...")
        dm_matrix, p_matrix = compare_models_dm(models, X_test, y_test, args.horizon)
        
        with open(output_dir / "dm_statistic.csv", 'w') as f:
            dm_matrix.to_csv(f)
        with open(output_dir / "dm_pvalue.csv", 'w') as f:
            p_matrix.to_csv(f)
    
    # Drift check
    if args.drift_check:
        logger.info("Checking for data drift...")
        # Load train data for comparison
        loader = UCIHouseholdLoader(config.data)
        train_df, _, _ = loader.run_pipeline()
        
        fetcher = WeatherFetcher(config.data.weather)
        train_weather = fetcher.align_with_data(
            fetcher.fetch_for_data_range(train_df.index), train_df
        )
        
        engineer = FeatureEngineer(config.data.features)
        train_feat = engineer.create_features(train_df, target_col, train_weather)
        
        X_train = train_feat[feature_cols].values
        
        drift_results = detect_drift(X_train, X_test, feature_cols)
        
        with open(output_dir / "drift_results.json", 'w') as f:
            json.dump(drift_results, f, indent=2, default=str)
    
    # Save results
    save_evaluation_results(results, output_dir)
    
    # Create plots
    if args.plots:
        logger.info("Generating plots...")
        create_evaluation_plots(results, output_dir / "plots")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    for name, result in results.items():
        if result.get('status') == 'success':
            m = result['metrics']
            print(f"\n{name}:")
            for metric, value in m.items():
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
        else:
            print(f"\n{name}: FAILED - {result.get('error')}")
    
    logger.info("Evaluation completed!")


if __name__ == "__main__":
    main()