from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelRate:
    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


class ModelPricing:
    def __init__(self, rates: dict[str, ModelRate]) -> None:
        self._rates = rates
        self._fallback = rates.get(
            "_default",
            ModelRate(input_per_1m=3.00, cached_input_per_1m=0.30, output_per_1m=15.00),
        )

    @classmethod
    def from_default(cls) -> ModelPricing:
        price_path = Path(__file__).with_name("model_prices.json")
        raw = json.loads(price_path.read_text(encoding="utf-8"))
        rates = {name: ModelRate(**vals) for name, vals in raw.items()}
        return cls(rates)

    def get_rate(self, model: str) -> ModelRate:
        normalized = model.removeprefix("models/")
        return self._rates.get(normalized, self._fallback)

    def estimate_cost_usd(
        self,
        model: str,
        prompt_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        rate = self.get_rate(model)
        safe_prompt = max(0, prompt_tokens)
        safe_output = max(0, output_tokens)
        safe_cached = min(max(0, cached_tokens), safe_prompt)
        uncached_prompt = safe_prompt - safe_cached
        return (
            (uncached_prompt / 1_000_000.0) * rate.input_per_1m
            + (safe_cached / 1_000_000.0) * rate.cached_input_per_1m
            + (safe_output / 1_000_000.0) * rate.output_per_1m
        )
