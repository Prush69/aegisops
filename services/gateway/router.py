from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_COMPLEX_KEYWORDS = {
    "analyze",
    "architect",
    "sql",
    "migration",
    "refactor",
    "debug",
    "deadlock",
    "async",
    "rollback",
    "compare",
    "json",
    "schema",
    "trace",
}


@dataclass(frozen=True)
class RoutePlan:
    tier: str  # "fast" | "balanced" | "frontier"
    primary_model: str
    fallback_models: list[str]
    complexity_score: float


class ComplexityRouter:
    """Pareto cost-quality router selecting fast, balanced, or frontier models."""

    def __init__(
        self,
        fast_model: str = "gemini-3.5-flash-lite",
        balanced_model: str = "gemini-3.8-flash",
        frontier_model: str = "gemini-4-argon",
    ) -> None:
        self.fast_model = fast_model
        self.balanced_model = balanced_model
        self.frontier_model = frontier_model

    def score_complexity(
        self,
        messages: list[dict[str, Any]],
        has_tools: bool = False,
        has_schema: bool = False,
    ) -> float:
        text = " ".join(str(m.get("content", "")) for m in messages)
        char_score = min(0.35, len(text) / 1200.0)
        code_score = 0.25 if "```" in text else 0.0
        words = set(text.lower().split())
        kw_hits = sum(1 for kw in _COMPLEX_KEYWORDS if any(kw in w for w in words))
        kw_score = min(0.30, kw_hits * 0.08)
        struct_score = (0.15 if has_tools else 0.0) + (0.15 if has_schema else 0.0)
        return min(1.0, char_score + code_score + kw_score + struct_score)

    def select_route(
        self,
        messages: list[dict[str, Any]],
        policy: str = "auto",
        alpha: float = 0.5,
        has_tools: bool = False,
        has_schema: bool = False,
        explicit_model: str | None = None,
    ) -> RoutePlan:
        if explicit_model and policy == "fixed":
            return RoutePlan(
                tier="fixed",
                primary_model=explicit_model,
                fallback_models=[self.balanced_model, self.fast_model],
                complexity_score=0.5,
            )

        score = self.score_complexity(messages, has_tools=has_tools, has_schema=has_schema)
        if policy == "cost":
            return RoutePlan(
                tier="fast",
                primary_model=self.fast_model,
                fallback_models=[self.balanced_model],
                complexity_score=score,
            )
        if policy == "quality":
            return RoutePlan(
                tier="frontier",
                primary_model=self.frontier_model,
                fallback_models=[self.balanced_model, self.fast_model],
                complexity_score=score,
            )

        # Pareto threshold: higher alpha biases toward frontier quality
        frontier_cutoff = max(0.25, 0.80 - 0.35 * alpha)
        balanced_cutoff = max(0.10, 0.45 - 0.25 * alpha)

        if score >= frontier_cutoff:
            return RoutePlan(
                tier="frontier",
                primary_model=self.frontier_model,
                fallback_models=[self.balanced_model, self.fast_model],
                complexity_score=score,
            )
        if score >= balanced_cutoff:
            return RoutePlan(
                tier="balanced",
                primary_model=self.balanced_model,
                fallback_models=[self.fast_model, self.frontier_model],
                complexity_score=score,
            )
        return RoutePlan(
            tier="fast",
            primary_model=self.fast_model,
            fallback_models=[self.balanced_model, self.frontier_model],
            complexity_score=score,
        )
