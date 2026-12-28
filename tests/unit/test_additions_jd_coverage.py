import json
import pytest

from evals.tuning import DistillationPipeline
from services.agent_runtime.adk_agent import ADKAgentSpec
from services.gateway.governance import GovernanceRegistry, UseCaseRiskRecord
from services.gateway.providers.base import ProviderResponse
from services.gateway.providers.vllm_adapter import VLLMProviderAdapter
from services.ingestion.connectors import EnterpriseWebhookConnector, SlackTeamsCard


def test_distillation_sft_dataset_and_ab_bootstrap(tmp_path):
    traces = [
        {"messages": [{"role": "user", "content": "SELECT total"}], "output": "SELECT id FROM invoices", "model": "gemini-4-argon", "schema_valid": True},
        {"messages": [{"role": "user", "content": "bad"}], "output": "bad", "schema_valid": False},
    ]
    out = tmp_path / "sft.jsonl"
    count = DistillationPipeline.build_sft_dataset(traces, out)
    assert count == 1
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["metadata"]["teacher_model"] == "gemini-4-argon"

    ab = DistillationPipeline.evaluate_ab([0.65, 0.68, 0.64, 0.66], [0.89, 0.91, 0.88, 0.90])
    assert ab.promote is True


def test_slack_card_governance_registry_and_vllm_config():
    card = SlackTeamsCard(
        title="OCR Confidence Below 0.85",
        tenant_id="acme",
        review_id="rev_123",
        summary="total_amount confidence=0.62",
        approve_url="http://localhost:3000/hitl/rev_123?approve=1",
        reject_url="http://localhost:3000/hitl/rev_123?approve=0",
    )
    payload = EnterpriseWebhookConnector.format_slack_payload(card)
    assert "[acme]" in payload["text"]

    reg = GovernanceRegistry()
    reg.register(UseCaseRiskRecord("uc_2", "Voice Support", "acme", "medium", "gemini-3.8-flash"))
    reg.record_event("uc_2", pii_block=True, injection_block=True)
    cases = {c["use_case_id"]: c for c in reg.list_use_cases()}
    assert cases["uc_2"]["pii_blocks"] == 1
    assert cases["uc_2"]["injection_blocks"] == 1

    vllm = VLLMProviderAdapter(base_url="http://vllm:8004/v1")
    assert vllm.name == "vllm"
    assert ProviderResponse(provider="vllm", model="qwen2.5-7b", text="hi").model == "qwen2.5-7b"


@pytest.mark.asyncio
async def test_adk_agent_spec_executes_tool():
    async def lookup_sla(tier: str) -> str:
        return f"{tier}:99.9%"

    agent = ADKAgentSpec(
        name="sla_advisor",
        model="gemini-3.8-flash",
        instruction="Check SLA tier",
        tools={"lookup_sla": lookup_sla},
    )
    res = await agent.run("What is enterprise SLA?", tool_name="lookup_sla", tool_args={"tier": "enterprise"})
    assert res["tool_result"] == "enterprise:99.9%"
