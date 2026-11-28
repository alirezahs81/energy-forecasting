"""
Data and concept drift detection for production monitoring.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
from scipy import stats
from scipy.spatial.distance import jensenshannon

logger = logging.getLogger(__name__)


class DriftDetector:
    """Base class for drift detectors."""
    
    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
        self.reference_data = None
        self.is_fitted = False
    
    def fit(self, reference: np.ndarray):
        """Fit detector on reference data."""
        self.reference_data = reference
        self.is_fitted = True
        return self
    
    def detect(self, current: np.ndarray) -> Tuple[bool, float, Dict]:
        """Detect drift in current data."""
        raise NotImplementedError


class PSIDriftDetector(DriftDetector):
    """
    Population Stability Index (PSI) drift detector.
    Commonly used in credit scoring and model monitoring.
    """
    
    def __init__(
        self,
        threshold: float = 0.1,
        n_bins: int = 10,
        binning_strategy: str = 'quantile'
    ):
        super().__init__(threshold)
        self.n_bins = n_bins
        self.binning_strategy = binning_strategy
        self.bin_edges = None
    
    def fit(self, reference: np.ndarray):
        self.reference_data = reference
        
        # Create bins based on reference
        if self.binning_strategy == 'quantile':
            # Quantile binning
            quantiles = np.linspace(0, 1, self.n_bins + 1)
            self.bin_edges = np.quantile(reference, quantiles)
            # Ensure unique edges
            self.bin_edges = np.unique(self.bin_edges)
        else:
            # Uniform binning
            self.bin_edges = np.linspace(
                reference.min(), reference.max(), self.n_bins + 1
            )
        
        self.is_fitted = True
        return self
    
    def _compute_psi(self, current: np.ndarray) -> Tuple[float, Dict]:
        """Compute PSI between reference and current."""
        if self.bin_edges is None:
            raise ValueError("Detector not fitted")
        
        # Histogram reference
        ref_hist, _ = np.histogram(self.reference_data, bins=self.bin_edges)
        ref_perc = ref_hist / len(self.reference_data)
        
        # Histogram current
        cur_hist, _ = np.histogram(current, bins=self.bin_edges)
        cur_perc = cur_hist / len(current)
        
        # Avoid division by zero
        ref_perc = np.maximum(ref_perc, 1e-6)
        cur_perc = np.maximum(cur_perc, 1e-6)
        
        # PSI formula
        psi = np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc))
        
        # Detailed breakdown
        details = {
            'psi': float(psi),
            'threshold': self.threshold,
            'drift_detected': psi > self.threshold,
            'reference_dist': ref_perc.tolist(),
            'current_dist': cur_perc.tolist(),
            'bin_edges': self.bin_edges.tolist(),
        }
        
        return psi, details
    
    def detect(self, current: np.ndarray) -> Tuple[bool, float, Dict]:
        """Detect drift using PSI."""
        if not self.is_fitted:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        psi, details = self._compute_psi(current)
        return details['drift_detected'], psi, details
    
    def detect_multivariate(
        self,
        current: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Detect drift for multiple features."""
        if current.ndim == 1:
            return self.detect(current)
        
        n_features = current.shape[1]
        feature_names = feature_names or [f'feature_{i}' for i in range(n_features)]
        
        results = {}
        overall_drift = False
        max_psi = 0
        
        for i in range(n_features):
            name = feature_names[i] if i < len(feature_names) else f'feature_{i}'
            
            # Fit on this feature
            self.fit(self.reference_data[:, i] if self.reference_data.ndim > 1 
                    else self.reference_data)
            
            drift, psi, details = self.detect(current[:, i])
            results[name] = details
            
            if drift:
                overall_drift = True
            max_psi = max(max_psi, psi)
        
        return {
            'overall_drift': overall_drift,
            'max_psi': max_psi,
            'threshold': self.threshold,
            'features': results
        }


class KSDetector(DriftDetector):
    """Kolmogorov-Smirnov test for distribution drift."""
    
    def __init__(self, threshold: float = 0.05):
        super().__init__(threshold)
        # threshold is p-value threshold
    
    def detect(self, current: np.ndarray) -> Tuple[bool, float, Dict]:
        if not self.is_fitted:
            raise ValueError("Detector not fitted")
        
        stat, p_value = stats.ks_2samp(self.reference_data, current)
        
        drift = p_value < self.threshold
        
        details = {
            'ks_statistic': float(stat),
            'p_value': float(p_value),
            'threshold': self.threshold,
            'drift_detected': drift,
        }
        
        return drift, p_value, details


class ADWINDetector(DriftDetector):
    """
    ADWIN (Adaptive Windowing) drift detector.
    Adaptive sliding window for concept drift detection.
    """
    
    def __init__(
        self,
        delta: float = 0.002,
        min_window: int = 10,
        max_window: int = 1000
    ):
        super().__init__(threshold=delta)
        self.delta = delta
        self.min_window = min_window
        self.max_window = max_window
        self.window = []
    
    def fit(self, reference: np.ndarray):
        self.reference_data = reference
        self.window = list(reference[-self.max_window:])
        self.is_fitted = True
        return self
    
    def detect(self, current: np.ndarray) -> Tuple[bool, float, Dict]:
        """Update window and detect drift."""
        drift_detected = False
        drift_score = 0.0
        
        for value in current:
            self.window.append(value)
            
            if len(self.window) > self.max_window:
                self.window.pop(0)
            
            if len(self.window) >= self.min_window * 2:
                # Check for significant difference between sub-windows
                drift_score = self._adwin_test()
                
                if drift_score > self.delta:
                    drift_detected = True
                    # Shrink window from the left
                    self.window = self.window[-self.min_window:]
                    break
        
        details = {
            'drift_score': drift_score,
            'threshold': self.delta,
            'drift_detected': drift_detected,
            'window_size': len(self.window),
        }
        
        return drift_detected, drift_score, details
    
    def _adwin_test(self) -> float:
        """ADWIN statistical test."""
        # Simplified version - compare means of two halves
        n = len(self.window)
        mid = n // 2
        
        first_half = self.window[:mid]
        second_half = self.window[mid:]
        
        if len(first_half) < 2 or len(second_half) < 2:
            return 0.0
        
        mean1 = np.mean(first_half)
        mean2 = np.mean(second_half)
        var1 = np.var(first_half, ddof=1)
        var2 = np.var(second_half, ddof=1)
        
        # Welch's t-test
        t_stat = abs(mean1 - mean2) / np.sqrt(var1/len(first_half) + var2/len(second_half))
        
        return float(t_stat)


class JSDetector(DriftDetector):
    """Jensen-Shannon divergence for multivariate drift."""
    
    def __init__(self, threshold: float = 0.1, n_bins: int = 20):
        super().__init__(threshold)
        self.n_bins = n_bins
    
    def fit(self, reference: np.ndarray):
        self.reference_data = reference
        self.is_fitted = True
        return self
    
    def detect(self, current: np.ndarray) -> Tuple[bool, float, Dict]:
        """Compute Jensen-Shannon divergence."""
        if not self.is_fitted:
            raise ValueError("Detector not fitted")
        
        # Flatten for multivariate
        ref_flat = self.reference_data.ravel()
        cur_flat = current.ravel()
        
        # Create histogram
        min_val = min(ref_flat.min(), cur_flat.min())
        max_val = max(ref_flat.max(), cur_flat.max())
        bins = np.linspace(min_val, max_val, self.n_bins + 1)
        
        ref_hist, _ = np.histogram(ref_flat, bins=bins, density=True)
        cur_hist, _ = np.histogram(cur_flat, bins=bins, density=True)
        
        # Add small epsilon
        ref_hist = ref_hist + 1e-10
        cur_hist = cur_hist + 1e-10
        
        # Normalize
        ref_hist = ref_hist / ref_hist.sum()
        cur_hist = cur_hist / cur_hist.sum()
        
        # JS divergence
        m = 0.5 * (ref_hist + cur_hist)
        js = 0.5 * (stats.entropy(ref_hist, m) + stats.entropy(cur_hist, m))
        
        drift = js > self.threshold
        
        details = {
            'js_divergence': float(js),
            'threshold': self.threshold,
            'drift_detected': drift,
        }
        
        return drift, js, details


class ModelPerformanceDriftDetector:
    """
    Detect drift by monitoring model performance degradation.
    """
    
    def __init__(
        self,
        metric: str = 'mae',
        window_size: int = 168,  # 1 week
        threshold_std: float = 2.0,
        min_samples: int = 50
    ):
        self.metric = metric
        self.window_size = window_size
        self.threshold_std = threshold_std
        self.min_samples = min_samples
        
        self.baseline_scores: List[float] = []
        self.recent_scores: List[float] = []
        self.baseline_mean = 0
        self.baseline_std = 1
    
    def set_baseline(self, scores: List[float]):
        """Set baseline performance."""
        self.baseline_scores = scores
        self.baseline_mean = np.mean(scores)
        self.baseline_std = np.std(scores) if np.std(scores) > 0 else 1e-6
    
    def update(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Update with new predictions and check for drift."""
        from energy_forecasting.evaluation.metrics import evaluate_predictions
        
        metrics = evaluate_predictions(y_true, y_pred, [self.metric])
        score = metrics.get(self.metric, np.nan)
        
        if not np.isnan(score):
            self.recent_scores.append(score)
            
            # Keep only recent window
            if len(self.recent_scores) > self.window_size:
                self.recent_scores = self.recent_scores[-self.window_size:]
        
        return self.check_drift()
    
    def check_drift(self) -> Dict:
        """Check if recent performance deviates from baseline."""
        if len(self.recent_scores) < self.min_samples:
            return {
                'drift_detected': False,
                'reason': 'insufficient_samples',
                'recent_mean': np.mean(self.recent_scores) if self.recent_scores else np.nan,
                'baseline_mean': self.baseline_mean,
            }
        
        recent_mean = np.mean(self.recent_scores)
        z_score = (recent_mean - self.baseline_mean) / self.baseline_std
        
        drift = abs(z_score) > self.threshold_std
        
        return {
            'drift_detected': drift,
            'z_score': float(z_score),
            'threshold': self.threshold_std,
            'recent_mean': float(recent_mean),
            'baseline_mean': float(self.baseline_mean),
            'baseline_std': float(self.baseline_std),
            'n_recent': len(self.recent_scores),
        }


def create_drift_detectors(
    reference_data: np.ndarray,
    feature_names: Optional[List[str]] = None,
    config: Optional[Dict] = None
) -> Dict[str, DriftDetector]:
    """Create a suite of drift detectors."""
    config = config or {}
    
    detectors = {
        'psi': PSIDriftDetector(
            threshold=config.get('psi_threshold', 0.1),
            n_bins=config.get('n_bins', 10)
        ),
        'ks': KSDetector(
            threshold=config.get('ks_threshold', 0.05)
        ),
        'js': JSDetector(
            threshold=config.get('js_threshold', 0.1),
            n_bins=config.get('n_bins', 20)
        ),
    }
    
    # Fit all detectors
    for name, detector in detectors.items():
        detector.fit(reference_data)
    
    return detectors


def check_all_drift(
    detectors: Dict[str, DriftDetector],
    current_data: np.ndarray,
    feature_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Run all drift detectors."""
    results = {}
    
    for name, detector in detectors.items():
        try:
            if hasattr(detector, 'detect_multivariate') and current_data.ndim > 1:
                drift, score, details = detector.detect(current_data[:, 0])
                results[name] = details
            else:
                drift, score, details = detector.detect(current_data)
                results[name] = details
        except Exception as e:
            logger.error(f"Detector {name} failed: {e}")
            results[name] = {'error': str(e), 'drift_detected': False}
    
    # Overall drift decision
    any_drift = any(r.get('drift_detected', False) for r in results.values())
    
    return {
        'overall_drift': any_drift,
        'detectors': results,
        'timestamp': pd.Timestamp.now().isoformat()
    }


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Test
    np.random.seed(42)
    
    # Reference data
    reference = np.random.normal(0, 1, 1000)
    
    # Current data (with drift)
    current_no_drift = np.random.normal(0, 1, 200)
    current_drift = np.random.normal(0.5, 1.2, 200)  # Mean and variance shift
    
    # Create detectors
    psi_detector = PSIDriftDetector(threshold=0.1).fit(reference)
    ks_detector = KSDetector(threshold=0.05).fit(reference)
    js_detector = JSDetector(threshold=0.1).fit(reference)
    
    # Test no drift
    print("No drift case:")
    for name, det in [('PSI', psi_detector), ('KS', ks_detector), ('JS', js_detector)]:
        drift, score, details = det.detect(current_no_drift)
        print(f"  {name}: drift={drift}, score={score:.4f}")
    
    # Test with drift
    print("\nWith drift:")
    for name, det in [('PSI', psi_detector), ('KS', ks_detector), ('JS', js_detector)]:
        drift, score, details = det.detect(current_drift)
        print(f"  {name}: drift={drift}, score={score:.4f}")
    
    # Multivariate
    print("\nMultivariate PSI:")
    ref_2d = np.random.normal(0, 1, (1000, 5))
    cur_2d = np.random.normal(0.3, 1.2, (200, 5))
    
    psi_detector_2d = PSIDriftDetector().fit(ref_2d)
    result = psi_detector_2d.detect_multivariate(cur_2d)
    print(f"  Overall drift: {result['overall_drift']}")
    for feat, det in result['features'].items():
        print(f"  {feat}: drift={det['drift_detected']}, psi={det['psi']:.4f}")