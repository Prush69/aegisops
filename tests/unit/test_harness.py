from services.agent_runtime.harness.compaction import (
    MessageRecord,
    build_compaction_prompt,
    needs_compaction,
    prune_tool_outputs,
)
from services.agent_runtime.harness.loop_detector import LoopDetector


def test_sliding_window_pruning_protects_recent_40k_and_marks_boundary():
    msgs = [MessageRecord(role="user", content="start", token_count=10)]
    # Old tool outputs totaling 25k tokens
    for i in range(5):
        msgs.append(MessageRecord(role="tool", content="x" * 20000, token_count=5000, tool_call_id=f"old_{i}"))
    msgs.append(MessageRecord(role="user", content="next turn", token_count=10))
    # Recent tool outputs totaling 45k tokens (protected)
    for i in range(9):
        msgs.append(MessageRecord(role="tool", content="y" * 20000, token_count=5000, tool_call_id=f"new_{i}"))

    reclaimed = prune_tool_outputs(msgs, protect_tokens=40_000, min_reclaim_tokens=20_000)
    assert reclaimed >= 20_000
    assert msgs[1].pruned_at is not None
    assert msgs[1].content == "old tool result content cleared"
    assert msgs[-1].pruned_at is None


def test_compaction_trigger_and_prompt():
    assert needs_compaction(latest_tokens=205_000, context_window=256_000) is True
    assert needs_compaction(latest_tokens=100_000, context_window=256_000) is False
    prompt = build_compaction_prompt(
        [
            MessageRecord(role="system", content="secret system prompt", token_count=100),
            MessageRecord(role="user", content="Fix billing query", token_count=10),
        ]
    )
    assert "secret system prompt" not in prompt
    assert "Original Goal" in prompt


def test_loop_detector_catches_exact_repeats_and_2n_cycles():
    ld = LoopDetector(max_exact_repeats=3, max_cycle_length=3)
    for _ in range(3):
        ld.record_tool_call("grep", {"path": "app.py", "pattern": "foo"})
    assert ld.check_for_loop() is not None

    ld.clear()
    for _ in range(2):
        ld.record_tool_call("read_file", {"path": "a.py"})
        ld.record_tool_call("grep", {"pattern": "bar"})
    msg = ld.check_for_loop()
    assert msg is not None and "cycle" in msg.lower()
