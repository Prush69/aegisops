import pytest

from services.agent_runtime.rag.chunker import chunk_markdown_hierarchical
from services.agent_runtime.rag.pipeline import RagPipeline, evaluate_rag_run


def test_hierarchical_contextual_chunker_preserves_headers_and_parents():
    doc = (
        "# Billing Policy\n\n"
        "## Refunds\n\n"
        "Enterprise customers receive full refunds within 30 days of invoice issue.\n\n"
        "## Late Fees\n\n"
        "Invoices overdue by 15 days incur a 2% monthly fee."
    )
    parents, children = chunk_markdown_hierarchical(
        doc_id="doc_billing",
        title="Billing Policy",
        text=doc,
        child_max_chars=70,
    )
    assert len(parents) >= 2
    assert len(children) >= len(parents)
    assert all(c.contextual_header.startswith("[Doc: Billing Policy") for c in children)
    parent_ids = {p.parent_id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)


@pytest.mark.asyncio
async def test_11_layer_rag_acl_hybrid_deletion_and_abstention():
    async def fake_embed(text: str) -> list[float]:
        # Deterministic 4-d embedding sensitive to refund/fee/security terms
        t = text.lower()
        return [
            1.0 if "refund" in t or "billing" in t else 0.1,
            1.0 if "fee" in t or "late" in t else 0.1,
            1.0 if "secret" in t or "admin" in t else 0.1,
            0.2,
        ]

    rag = RagPipeline(embed_fn=fake_embed)

    # 1. Content-addressed ingest (same content twice -> deduped)
    ing1 = await rag.ingest(
        tenant_id="ten_a",
        doc_id="doc_1",
        title="Billing Policy",
        text="# Billing\n\n## Refunds\nEnterprise refunds are approved within 30 days.",
        allowed_roles=["operator", "admin"],
    )
    assert ing1["status"] == "indexed"

    ing_dup = await rag.ingest(
        tenant_id="ten_a",
        doc_id="doc_1",
        title="Billing Policy",
        text="# Billing\n\n## Refunds\nEnterprise refunds are approved within 30 days.",
        allowed_roles=["operator", "admin"],
    )
    assert ing_dup["status"] == "unchanged"

    # Admin-only secret doc in same tenant
    await rag.ingest(
        tenant_id="ten_a",
        doc_id="doc_secret",
        title="Admin Keys",
        text="# Secrets\nMaster admin rotation key is rotated quarterly.",
        allowed_roles=["admin"],
    )

    # 2. ACL pre-filtering: viewer/operator cannot see admin-only doc
    res_op = await rag.query(
        tenant_id="ten_a",
        role="operator",
        query="master admin rotation key",
        top_k=3,
    )
    assert all(h["doc_id"] != "doc_secret" for h in res_op["evidence"])

    # 3. Cross-tenant isolation: ten_b sees nothing from ten_a
    res_b = await rag.query(tenant_id="ten_b", role="admin", query="Enterprise refunds", top_k=3)
    assert res_b["abstained"] is True
    assert res_b["evidence"] == []

    # 4. Deletion tracking removes chunks completely
    deleted = await rag.delete_document(tenant_id="ten_a", doc_id="doc_1")
    assert deleted is True
    res_after_del = await rag.query(tenant_id="ten_a", role="operator", query="Enterprise refunds", top_k=3)
    assert res_after_del["abstained"] is True


def test_rag_evaluation_metrics_recall_mrr_ndcg():
    metrics = evaluate_rag_run(
        retrieved_doc_ids=["doc_2", "doc_1", "doc_3"],
        relevant_doc_ids={"doc_1", "doc_3"},
        k=3,
    )
    assert abs(metrics["recall_at_k"] - 1.0) < 1e-9
    assert abs(metrics["mrr"] - 0.5) < 1e-9
    assert 0.0 < metrics["ndcg_at_k"] <= 1.0
