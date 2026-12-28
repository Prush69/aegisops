import pytest

from services.ingestion.sql_policy import SQLPolicyCompiler, SQLPolicyError


def test_sql_policy_injects_rls_and_clamps_limit():
    compiler = SQLPolicyCompiler(max_limit=100)
    compiled = compiler.compile(
        "SELECT i.id, i.amount FROM invoices i WHERE i.status = 'paid' LIMIT 500",
        tenant_id="tenant_acme",
    )
    assert "tenant_acme" in compiled
    assert "i.tenant_id = 'tenant_acme'" in compiled
    assert "LIMIT 100" in compiled


def test_sql_policy_blocks_mutations_unknown_columns_and_fanout():
    compiler = SQLPolicyCompiler()
    with pytest.raises(SQLPolicyError, match="Only SELECT"):
        compiler.compile("DELETE FROM invoices WHERE id = '1'", tenant_id="t1")

    with pytest.raises(SQLPolicyError, match="allowlist"):
        compiler.compile("SELECT secret_hash FROM users", tenant_id="t1")

    with pytest.raises(SQLPolicyError, match="Fan-out"):
        compiler.compile(
            "SELECT SUM(i.amount) FROM invoices i JOIN invoice_items ii ON i.id = ii.invoice_id",
            tenant_id="t1",
        )
