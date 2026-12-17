from services.gateway.pricing import ModelPricing


def test_estimate_cost_with_cached_discount():
    pricing = ModelPricing.from_default()
    # gemini-3.8-flash: input $0.30/1M, cached $0.03/1M, output $1.20/1M
    cost = pricing.estimate_cost_usd(
        model="gemini-3.8-flash",
        prompt_tokens=1_000_000,
        output_tokens=500_000,
        cached_tokens=500_000,
    )
    # 500k uncached input ($0.15) + 500k cached input ($0.015) + 500k output ($0.60) = $0.765
    assert abs(cost - 0.765) < 1e-9


def test_estimate_cost_clamps_cached_exceeding_prompt():
    pricing = ModelPricing.from_default()
    cost = pricing.estimate_cost_usd(
        model="gemini-3.5-flash-lite",
        prompt_tokens=1000,
        output_tokens=0,
        cached_tokens=5000,
    )
    assert cost >= 0.0


def test_unknown_model_uses_conservative_fallback():
    pricing = ModelPricing.from_default()
    cost = pricing.estimate_cost_usd(
        model="unknown-future-model",
        prompt_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    assert cost > 0.0
