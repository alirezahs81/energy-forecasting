"""
Time-series cross-validation utilities for the Energy Forecasting System.

Provides leakage-free expanding-window CV over chronological data, plus
helper functions used by the trainer and hyperparameter optimizer.
"""
from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from energy_forecasting.evaluation.metrics import (
    evaluate_predictions,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, pd.DataFrame, pd.Series]
Fold = Tuple[np.ndarray, np.ndarray]


def _to_numpy(value: ArrayLike) -> np.ndarray:
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.values
    return np.asarray(value)


@dataclass
class TimeSeriesCVSplitter:
    """Expanding-window time-series cross-validation splitter.

    Generates `n_splits` folds. Each fold trains on everything before its
    validation window (plus `gap` skipped samples) — no future information
    ever leaks into training.
    """

    n_splits: int = 5
    val_size: int = 24
    gap: int = 0
    min_train_size: int = 100
    expanding: bool = True
    _folds: List[Fold] = field(default=None, repr=False, init=False)

    def split(self, X: ArrayLike, y: Optional[ArrayLike] = None) -> List[Fold]:
        """Generate (train_indices, val_indices) pairs."""
        n_samples = len(X)
        folds: List[Fold] = []

        # Work backwards so the last fold's validation ends at the series end.
        for i in range(self.n_splits):
            val_end = n_samples - i * self.val_size
            val_start = val_end - self.val_size
            train_end = val_start - self.gap

            if train_end < self.min_train_size or val_start <= 0:
                break

            train_start = 0 if self.expanding else train_end - self.min_train_size
            folds.append(
                (np.arange(train_start, train_end), np.arange(val_start, val_end))
            )

        if not folds:
            raise ValueError(
                f"Not enough samples ({n_samples}) for {self.n_splits} folds "
                f"with val_size={self.val_size} and min_train_size={self.min_train_size}"
            )

        # Chronological order: earliest validation window first.
        folds.reverse()
        self._folds = folds
        return folds

    # Alias used by some sklearn-style splitters.
    get_n_splits = lambda self, X=None, y=None, groups=None: self.n_splits  # noqa: E731

    def __len__(self) -> int:
        return self.n_splits


def _resolve_folds(
    cv_splitter: Union[None, int, Sequence[Fold], Any],
    X: ArrayLike,
    y: Optional[ArrayLike],
    val_size: int = 24,
) -> List[Fold]:
    """Normalize whatever was passed as `cv_splitter` into fold index pairs."""
    if cv_splitter is None:
        return TimeSeriesCVSplitter(val_size=val_size).split(X, y)
    if isinstance(cv_splitter, int):
        return TimeSeriesCVSplitter(n_splits=cv_splitter, val_size=val_size).split(X, y)
    if hasattr(cv_splitter, "split"):
        return list(cv_splitter.split(X, y))
    if hasattr(cv_splitter, "generate_folds"):
        return list(cv_splitter.generate_folds(X, y))
    # Already a list of (train_idx, val_idx) pairs?
    return list(cv_splitter)


def _fit_predict_fold(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a deep copy of the model on one fold and predict the validation part."""
    model_copy = deepcopy(model)
    model_copy.fit(X[train_idx], y[train_idx])
    y_pred = model_copy.predict(X[val_idx])
    return y_pred, y[val_idx]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute the standard regression metric suite for one fold.

    Delegates to the shared evaluation module; falls back to MAE/RMSE/MAPE
    directly if the combined evaluator is unavailable.
    """
    try:
        return evaluate_predictions(y_true, y_pred)
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("evaluate_predictions failed (%s); using basic metrics", exc)
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        }


def time_series_cv_score(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    cv_splitter: Union[None, int, Sequence[Fold], Any] = None,
    scoring: str = "mae",
    val_size: int = 24,
    **fit_kwargs: Any,
) -> float:
    """Return the mean CV score across all folds.

    All supported scorings are errors (lower is better): mae, rmse, mse,
    mape, smape.
    """
    X_arr = _to_numpy(X)
    y_arr = _to_numpy(y)
    folds = _resolve_folds(cv_splitter, X_arr, y_arr, val_size=val_size)

    scorers = {
        "mae": mean_absolute_error,
        "mse": mean_squared_error,
        "rmse": lambda t, p: float(np.sqrt(mean_squared_error(t, p))),
        "mape": mean_absolute_percentage_error,
        "smape": _smape,
    }
    scorer = scorers.get(str(scoring).lower())
    if scorer is None:
        raise ValueError(f"Unknown scoring '{scoring}'. Available: {list(scorers)}")

    scores: List[float] = []
    for train_idx, val_idx in folds:
        y_pred, y_true = _fit_predict_fold(model, X_arr, y_arr, train_idx, val_idx)
        scores.append(float(scorer(y_true, y_pred)))

    mean_score = float(np.mean(scores))
    logger.debug("CV %s: %.4f over %d folds", scoring, mean_score, len(folds))
    return mean_score


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom = np.maximum(denom, 1e-8)
    return float(np.mean(np.abs(y_true - y_pred) / denom * 200))


def cross_validate_model(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    cv_splitter: Union[None, int, Sequence[Fold], Any] = None,
    val_size: int = 24,
    scoring: str = "mae",
    verbose: bool = True,
    **fit_kwargs: Any,
) -> Dict[str, Any]:
    """Run full cross-validation and return per-fold and overall metrics."""
    X_arr = _to_numpy(X)
    y_arr = _to_numpy(y)
    folds = _resolve_folds(cv_splitter, X_arr, y_arr, val_size=val_size)

    fold_metrics: List[Dict[str, float]] = []
    all_pred_parts: List[np.ndarray] = []
    all_true_parts: List[np.ndarray] = []

    for i, (train_idx, val_idx) in enumerate(folds):
        y_pred, y_true = _fit_predict_fold(model, X_arr, y_arr, train_idx, val_idx)
        metrics = compute_metrics(y_true, y_pred)
        metrics["fold"] = i
        metrics["train_size"] = int(len(train_idx))
        metrics["val_size"] = int(len(val_idx))
        fold_metrics.append(metrics)
        all_pred_parts.append(y_pred)
        all_true_parts.append(y_true)

        if verbose:
            logger.info(
                "Fold %d/%d | train=%d val=%d | mae=%.4f rmse=%.4f",
                i + 1, len(folds), len(train_idx), len(val_idx),
                metrics.get("mae", float("nan")), metrics.get("rmse", float("nan")),
            )

    overall_metrics = compute_metrics(
        np.concatenate(all_true_parts), np.concatenate(all_pred_parts)
    )

    return {
        "fold_metrics": fold_metrics,
        "overall_metrics": overall_metrics,
        "n_folds": len(folds),
        "mean_score": float(overall_metrics.get(scoring, overall_metrics.get("mae", np.nan))),
        "std_score": float(
            np.std([m.get(scoring, m.get("mae", np.nan)) for m in fold_metrics])
        ),
    }


def cross_validate_multiple_models(
    models: Dict[str, Any],
    X: ArrayLike,
    y: ArrayLike,
    cv_splitter: Union[None, int, Sequence[Fold], Any] = None,
    val_size: int = 24,
    scoring: str = "mae",
    verbose: bool = True,
    **fit_kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Cross-validate several models over the same folds."""
    results: Dict[str, Dict[str, Any]] = {}
    for name, model in models.items():
        if verbose:
            logger.info("Cross-validating %s ...", name)
        try:
            results[name] = cross_validate_model(
                model, X, y, cv_splitter, val_size=val_size,
                scoring=scoring, verbose=verbose, **fit_kwargs,
            )
        except Exception as exc:
            logger.warning("CV failed for %s: %s", name, exc)
            results[name] = {"error": str(exc)}
    return results


def compare_models(
    models: Dict[str, Any],
    X: ArrayLike,
    y: ArrayLike,
    cv_splitter: Union[None, int, Sequence[Fold], Any] = None,
    val_size: int = 24,
    scoring: str = "mae",
    **fit_kwargs: Any,
) -> "pd.DataFrame":
    """Cross-validate models and return a comparison table sorted best-first."""
    results = cross_validate_multiple_models(
        models, X, y, cv_splitter, val_size=val_size, scoring=scoring, **fit_kwargs
    )
    rows = []
    for name, res in results.items():
        if "error" in res:
            rows.append({"model": name, scoring: np.nan, "error": res["error"]})
        else:
            row = {"model": name, scoring: res["mean_score"], "std": res["std_score"],
                   "n_folds": res["n_folds"]}
            rows.append(row)

    df = pd.DataFrame(rows).sort_values(scoring, na_position="last")
    return df.reset_index(drop=True)
