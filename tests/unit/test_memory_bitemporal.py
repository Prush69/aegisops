from datetime import datetime, timedelta, timezone

from services.agent_runtime.memory.bitemporal import BiTemporalGraph
from services.agent_runtime.memory.manager import TieredMemoryManager


def test_bitemporal_graph_invalidates_stale_facts_and_supports_time_travel():
    graph = BiTemporalGraph()
    t1 = datetime(2026, 1, 10, tzinfo=timezone.utc)
    t2 = datetime(2026, 2, 1, tzinfo=timezone.utc)

    # Initial fact: callback scheduled for Monday
    graph.assert_fact(
        tenant_id="ten_a",
        subject="cust_101",
        predicate="callback_day",
        obj="Monday",
        valid_from=t1,
    )
    # Later fact: customer rescheduled to Friday (invalidates Monday)
    graph.assert_fact(
        tenant_id="ten_a",
        subject="cust_101",
        predicate="callback_day",
        obj="Friday",
        valid_from=t2,
    )

    current = graph.query_facts(tenant_id="ten_a", subject="cust_101")
    assert len(current) == 1
    assert current[0].obj == "Friday"

    # Point-in-time query in January still sees Monday
    jan = graph.query_facts(tenant_id="ten_a", subject="cust_101", as_of=t1 + timedelta(days=5))
    assert len(jan) == 1
    assert jan[0].obj == "Monday"

    # Cross-tenant isolation
    assert graph.query_facts(tenant_id="ten_b", subject="cust_101") == []


def test_tiered_memory_working_blocks_and_episodic_consolidation():
    mem = TieredMemoryManager(episodic_limit=3)
    mem.set_core_block("ten_a", "cust_101", "policy", "VIP customer: escalate billing > $500")
    for i in range(5):
        mem.append_episode("ten_a", "cust_101", f"Turn {i}: discussed invoice")
    ctx = mem.render_memory_context("ten_a", "cust_101")
    assert "VIP customer" in ctx
    assert "Turn 4" in ctx
    assert "Turn 0" not in ctx  # evicted from bounded episodic window
