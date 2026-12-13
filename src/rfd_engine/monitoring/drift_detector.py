"""Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) drift detector."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np
from scipy.stats import ks_2samp

from rfd_engine.features.reducers import FeatureVector
from rfd_engine.serving.runtime import FEATURE_ORDER
from rfd_engine.shield.contracts import DriftThresholds
from rfd_engine.shield.decimal_utils import to_decimal_18_4

DriftStatus = Literal["HEALTHY", "WARNING_DRIFT_MONITOR", "CRITICAL_DRIFT"]


@dataclass(frozen=True)
class FeatureDriftMetric:
    """PSI and KS statistical drift metrics for a single feature."""

    feature_name: str
    psi: Decimal
    ks_statistic: Decimal
    ks_p_value: Decimal
    status: DriftStatus

    def to_dict(self) -> dict[str, str]:
        """Serialize metric fields to JSON-safe strings."""
        return {
            "feature_name": self.feature_name,
            "psi": str(self.psi),
            "ks_statistic": str(self.ks_statistic),
            "ks_p_value": str(self.ks_p_value),
            "status": self.status,
        }


@dataclass(frozen=True)
class DriftReport:
    """Aggregated drift report across all model input features."""

    overall_status: DriftStatus
    max_psi: Decimal
    min_ks_p_value: Decimal
    metrics: tuple[FeatureDriftMetric, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize report into JSON-compatible structure."""
        return {
            "overall_status": self.overall_status,
            "max_psi": str(self.max_psi),
            "min_ks_p_value": str(self.min_ks_p_value),
            "metrics": [m.to_dict() for m in self.metrics],
        }


class PsiKsDriftDetector:
    """Computes PSI and two-sample Kolmogorov-Smirnov tests over feature windows."""

    def __init__(self, thresholds: DriftThresholds, *, bins: int = 10) -> None:
        if bins < 2:
            raise ValueError("bins must be at least 2.")
        self._thresholds = thresholds
        self._bins = bins

    def compute_psi(self, baseline: Sequence[float], current: Sequence[float]) -> Decimal:
        """Compute Population Stability Index between baseline and current samples."""
        if not baseline or not current:
            raise ValueError("baseline and current distributions must be non-empty.")

        base_arr = np.asarray(baseline, dtype=np.float64)
        curr_arr = np.asarray(current, dtype=np.float64)

        quantiles = np.linspace(0.0, 1.0, self._bins + 1)
        unique_edges = np.unique(np.quantile(base_arr, quantiles))
        if len(unique_edges) < 2:
            center = float(unique_edges[0])
            edges = np.array([-np.inf, center - 1e-9, center + 1e-9, np.inf], dtype=np.float64)
        else:
            edges = unique_edges.copy()
            edges[0] = -np.inf
            edges[-1] = np.inf

        base_counts = np.histogram(base_arr, bins=edges)[0].astype(np.float64)
        curr_counts = np.histogram(curr_arr, bins=edges)[0].astype(np.float64)

        base_pct = np.clip(base_counts / float(len(base_arr)), 1e-6, None)
        curr_pct = np.clip(curr_counts / float(len(curr_arr)), 1e-6, None)

        psi_val = float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))
        return to_decimal_18_4(f"{max(0.0, psi_val):.6f}")

    def compute_ks(
        self,
        baseline: Sequence[float],
        current: Sequence[float],
    ) -> tuple[Decimal, Decimal]:
        """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
        if not baseline or not current:
            raise ValueError("baseline and current distributions must be non-empty.")

        base_arr = np.asarray(baseline, dtype=np.float64)
        curr_arr = np.asarray(current, dtype=np.float64)
        result = ks_2samp(base_arr, curr_arr)
        stat = to_decimal_18_4(f"{float(result.statistic):.6f}")
        p_val = to_decimal_18_4(f"{float(result.pvalue):.6f}")
        return stat, p_val

    def evaluate_vectors(
        self,
        baseline_vectors: Sequence[FeatureVector],
        current_vectors: Sequence[FeatureVector],
    ) -> DriftReport:
        """Evaluate PSI and KS across all feature dimensions of two vector batches."""
        if not baseline_vectors or not current_vectors:
            raise ValueError("Both baseline_vectors and current_vectors must be non-empty.")

        metrics: list[FeatureDriftMetric] = []
        max_psi = Decimal("0.0000")
        min_p = Decimal("1.0000")
        overall: DriftStatus = "HEALTHY"

        for feat_name in FEATURE_ORDER:
            base_vals = [float(getattr(vec, feat_name)) for vec in baseline_vectors]
            curr_vals = [float(getattr(vec, feat_name)) for vec in current_vectors]
            psi = self.compute_psi(base_vals, curr_vals)
            ks_stat, ks_p = self.compute_ks(base_vals, curr_vals)

            if (
                psi >= self._thresholds.psi_critical
                or ks_p < self._thresholds.ks_p_value_critical
            ):
                feat_status: DriftStatus = "CRITICAL_DRIFT"
            elif psi >= self._thresholds.psi_warning:
                feat_status = "WARNING_DRIFT_MONITOR"
            else:
                feat_status = "HEALTHY"

            if psi > max_psi:
                max_psi = psi
            if ks_p < min_p:
                min_p = ks_p
            if feat_status == "CRITICAL_DRIFT":
                overall = "CRITICAL_DRIFT"
            elif feat_status == "WARNING_DRIFT_MONITOR" and overall == "HEALTHY":
                overall = "WARNING_DRIFT_MONITOR"

            metrics.append(
                FeatureDriftMetric(
                    feature_name=feat_name,
                    psi=psi,
                    ks_statistic=ks_stat,
                    ks_p_value=ks_p,
                    status=feat_status,
                )
            )

        return DriftReport(
            overall_status=overall,
            max_psi=max_psi,
            min_ks_p_value=min_p,
            metrics=tuple(metrics),
        )
