import pytest

from services.gateway.cache import SemanticCache, optimize_prefix_order


def test_optimize_prefix_order_keeps_system_first():
    msgs = [
        {"role": "user", "content": "hello"},
        {"role": "system", "content": "You are an assistant."},
        {"role": "assistant", "content": "hi"},
    ]
    ordered = optimize_prefix_order(msgs)
    assert ordered[0]["role"] == "system"
    assert [m["role"] for m in ordered] == ["system", "user", "assistant"]


@pytest.mark.asyncio
async def test_semantic_cache_rejects_mismatched_numbers_and_polarity():
    cache = SemanticCache(similarity_threshold=0.85, ttl_seconds=60)
    vec = [1.0, 0.0, 0.0]

    await cache.store(
        tenant_id="ten_a",
        model="gemini-3.8-flash",
        query_text="Approve invoice #102 for Acme",
        embedding=vec,
        response_text="Approved #102",
    )

    # Exact / paraphrased same intent & number -> HIT
    hit = await cache.lookup(
        tenant_id="ten_a",
        model="gemini-3.8-flash",
        query_text="Please approve invoice #102 for Acme",
        embedding=[0.99, 0.05, 0.0],
    )
    assert hit is not None
    assert hit.response_text == "Approved #102"

    # High cosine similarity but different invoice number -> MUST MISS
    miss_num = await cache.lookup(
        tenant_id="ten_a",
        model="gemini-3.8-flash",
        query_text="Approve invoice #103 for Acme",
        embedding=[0.99, 0.02, 0.0],
    )
    assert miss_num is None

    # High cosine similarity but opposite action (Reject vs Approve) -> MUST MISS
    miss_pol = await cache.lookup(
        tenant_id="ten_a",
        model="gemini-3.8-flash",
        query_text="Reject invoice #102 for Acme",
        embedding=[0.99, 0.02, 0.0],
    )
    assert miss_pol is None

    # Cross-tenant isolation -> MUST MISS
    miss_tenant = await cache.lookup(
        tenant_id="ten_b",
        model="gemini-3.8-flash",
        query_text="Approve invoice #102 for Acme",
        embedding=vec,
    )
    assert miss_tenant is None
