from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Sequence


def check_anti_leakage(train_texts: Sequence[str], eval_texts: Sequence[str]) -> list[str]:
    """Verify zero exact/normalized overlap between train and eval splits."""
    norm = lambda s: " ".join(s.lower().split())
    train_set = {norm(t) for t in train_texts}
    leaks = [e for e in eval_texts if norm(e) in train_set]
    return leaks


@dataclass
class BootstrapPromotionResult:
    baseline_mean: float
    candidate_mean: float
    delta_mean: float
    ci_95_low: float
    ci_95_high: float
    promote: bool
    rollback_digest: str


def paired_bootstrap_gate(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    min_improvement: float = 0.0,
) -> BootstrapPromotionResult:
    """Paired bootstrap 95% CI promotion gate with deterministic rollback digest."""
    if len(baseline_scores) != len(candidate_scores) or not baseline_scores:
        raise ValueError("baseline_scores and candidate_scores must be non-empty and equal length")

    n = len(baseline_scores)
    diffs = [c - b for b, c in zip(baseline_scores, candidate_scores)]
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    low = boot_means[int(0.025 * n_resamples)]
    high = boot_means[int(0.975 * n_resamples)]
    base_mean = sum(baseline_scores) / n
    cand_mean = sum(candidate_scores) / n
    delta_mean = cand_mean - base_mean
    promote = low >= min_improvement and cand_mean >= base_mean

    digest = hashlib.sha256(
        json.dumps({"baseline": list(baseline_scores), "candidate": list(candidate_scores)}).encode("utf-8")
    ).hexdigest()[:16]

    return BootstrapPromotionResult(
        baseline_mean=round(base_mean, 4),
        candidate_mean=round(cand_mean, 4),
        delta_mean=round(delta_mean, 4),
        ci_95_low=round(low, 4),
        ci_95_high=round(high, 4),
        promote=promote,
        rollback_digest=f"rb_{digest}",
    )


def evaluate_trajectory_gate(steps: Sequence[str], max_steps: int = 12) -> tuple[bool, str]:
    """Ensure agent trajectory is loop-free and within step budget."""
    if len(steps) > max_steps:
        return False, f"Trajectory exceeded max_steps ({len(steps)} > {max_steps})"
    for i in range(len(steps) - 1):
        if steps[i] == steps[i + 1]:
            return False, f"Consecutive repeated step detected: {steps[i]}"
    return True, "ok"
