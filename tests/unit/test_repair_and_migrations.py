from services.ingestion.migrations import MigrationRehearsal
from services.ingestion.repair import CSVRepairEngine


def test_csv_repair_normalizes_currency_bom_and_quarantines_bad_rows():
    raw = (
        "\ufeffinvoice_id,tenant_id,amount\n"
        "INV-1,t1,\"$1,250.50\",,\n"
        "INV-2,t1,not_a_number\n"
        ",t1,500\n"
        "INV-3,t1,200\n"
    ).encode("utf-8")

    engine = CSVRepairEngine(
        expected_columns=["invoice_id", "tenant_id", "amount"],
        numeric_columns={"amount"},
        required_columns={"invoice_id", "tenant_id"},
    )
    res = engine.repair_and_validate(raw)
    assert len(res.valid_rows) == 2
    assert res.valid_rows[0]["amount"] == 1250.50
    assert res.repaired_count >= 1
    assert len(res.quarantined_rows) == 2


def test_migration_rehearsal_verifies_assertions_and_rollback():
    rehearsal = MigrationRehearsal()
    receipt = rehearsal.rehearse(
        seed_sql="CREATE TABLE invoices (id TEXT PRIMARY KEY, tenant_id TEXT, total REAL);",
        up_sql="CREATE TABLE invoice_audit (id TEXT PRIMARY KEY, invoice_id TEXT);",
        down_sql="DROP TABLE invoice_audit;",
        assertions=["SELECT COUNT(*) = 1 FROM sqlite_master WHERE type='table' AND name='invoice_audit'"],
    )
    assert receipt.passed is True
    assert receipt.rollback_verified is True
