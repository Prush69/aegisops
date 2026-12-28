from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def compute_psi(expected: Sequence[float], actual: Sequence[float], bins: int = 10) -> float:
    """Population Stability Index (PSI) across quantile-free uniform range bins."""
    if not expected or not actual:
        return 0.0
    lo = min(min(expected), min(actual))
    hi = max(max(expected), max(actual))
    if hi == lo:
        return 0.0
    width = (hi - lo) / bins
    eps = 1e-6

    exp_counts = [0] * bins
    act_counts = [0] * bins
    for v in expected:
        idx = min(bins - 1, max(0, int((v - lo) / width)))
        exp_counts[idx] += 1
    for v in actual:
        idx = min(bins - 1, max(0, int((v - lo) / width)))
        act_counts[idx] += 1

    psi = 0.0
    n_e, n_a = len(expected), len(actual)
    for ec, ac in zip(exp_counts, act_counts):
        ep = max(eps, ec / n_e)
        ap = max(eps, ac / n_a)
        psi += (ap - ep) * math.log(ap / ep)
    return round(psi, 6)


def compute_ks_statistic(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D-statistic."""
    if not sample_a or not sample_b:
        return 0.0
    a = sorted(sample_a)
    b = sorted(sample_b)
    all_vals = sorted(set(a) | set(b))
    n_a, n_b = len(a), len(b)
    i = j = 0
    max_d = 0.0
    for x in all_vals:
        while i < n_a and a[i] <= x:
            i += 1
        while j < n_b and b[j] <= x:
            j += 1
        d = abs((i / n_a) - (j / n_b))
        if d > max_d:
            max_d = d
    return round(max_d, 6)


def compute_centroid_cosine_drift(
    baseline_embeddings: Sequence[Sequence[float]],
    current_embeddings: Sequence[Sequence[float]],
) -> float:
    """1 - cosine_similarity(centroid_baseline, centroid_current)."""
    if not baseline_embeddings or not current_embeddings:
        return 0.0
    dim = len(baseline_embeddings[0])
    c_base = [sum(v[d] for v in baseline_embeddings) / len(baseline_embeddings) for d in range(dim)]
    c_curr = [sum(v[d] for v in current_embeddings) / len(current_embeddings) for d in range(dim)]
    dot = sum(x * y for x, y in zip(c_base, c_curr))
    norm_b = math.sqrt(sum(x * x for x in c_base))
    norm_c = math.sqrt(sum(x * x for x in c_curr))
    if norm_b == 0.0 or norm_c == 0.0:
        return 1.0
    cos_sim = max(-1.0, min(1.0, dot / (norm_b * norm_c)))
    return round(1.0 - cos_sim, 6)


@dataclass
class DriftReport:
    latency_psi: float
    latency_ks: float
    embedding_cosine_drift: float
    schema_failure_delta: float
    refusal_rate_delta: float
    drifted: bool
    reasons: list[str]


class DriftMonitor:
    """Detects statistical, semantic, schema, and refusal drift against golden windows."""

    def __init__(
        self,
        psi_threshold: float = 0.25,
        ks_threshold: float = 0.30,
        cosine_drift_threshold: float = 0.15,
        rate_delta_threshold: float = 0.05,
    ) -> None:
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.cosine_drift_threshold = cosine_drift_threshold
        self.rate_delta_threshold = rate_delta_threshold

    def evaluate(
        self,
        *,
        baseline_latencies: Sequence[float],
        current_latencies: Sequence[float],
        baseline_embeddings: Sequence[Sequence[float]],
        current_embeddings: Sequence[Sequence[float]],
        baseline_schema_fail_rate: float,
        current_schema_fail_rate: float,
        baseline_refusal_rate: float,
        current_refusal_rate: float,
    ) -> DriftReport:
        psi = compute_psi(baseline_latencies, current_latencies)
        ks = compute_ks_statistic(baseline_latencies, current_latencies)
        cos_drift = compute_centroid_cosine_drift(baseline_embeddings, current_embeddings)
        schema_delta = round(current_schema_fail_rate - baseline_schema_fail_rate, 6)
        refusal_delta = round(current_refusal_rate - baseline_refusal_rate, 6)

        reasons: list[str] = []
        if psi > self.psi_threshold:
            reasons.append(f"latency_psi={psi} > {self.psi_threshold}")
        if ks > self.ks_threshold:
            reasons.append(f"latency_ks={ks} > {self.ks_threshold}")
        if cos_drift > self.cosine_drift_threshold:
            reasons.append(f"embedding_cosine_drift={cos_drift} > {self.cosine_drift_threshold}")
        if schema_delta > self.rate_delta_threshold:
            reasons.append(f"schema_failure_delta={schema_delta} > {self.rate_delta_threshold}")
        if abs(refusal_delta) > self.rate_delta_threshold:
            reasons.append(f"refusal_rate_delta={refusal_delta} > {self.rate_delta_threshold}")

        return DriftReport(
            latency_psi=psi,
            latency_ks=ks,
            embedding_cosine_drift=cos_drift,
            schema_failure_delta=schema_delta,
            refusal_rate_delta=refusal_delta,
            drifted=len(reasons) > 0,
            reasons=reasons,
        )
