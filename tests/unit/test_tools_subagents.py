import pytest

from services.agent_runtime.tools.registry import CapabilityToolRegistry, ToolSpec
from services.agent_runtime.tools.subagents import SubagentDefinition, SubagentRunner


@pytest.mark.asyncio
async def test_capability_allowlist_and_mcp_namespacing():
    reg = CapabilityToolRegistry()

    async def read_invoice(args: dict) -> str:
        return f"invoice:{args['id']}"

    async def delete_account(args: dict) -> str:
        return "deleted"

    reg.register(ToolSpec(name="read_invoice", description="Read invoice", is_mutating=False, fn=read_invoice))
    reg.register(ToolSpec(name="delete_account", description="Delete account", is_mutating=True, fn=delete_account))
    reg.register_mcp_tool(
        server_name="crm",
        tool_name="lookup_customer",
        description="Lookup CRM record",
        fn=lambda args: f"crm:{args.get('email')}",
    )

    assert "crm__lookup_customer" in reg.list_names()

    # Viewer / support role allowlist blocks delete_account
    with pytest.raises(PermissionError):
        await reg.invoke("delete_account", {"id": "1"}, allowed_tools={"read_invoice", "crm__lookup_customer"})

    out = await reg.invoke("read_invoice", {"id": "42"}, allowed_tools={"read_invoice", "crm__lookup_customer"})
    assert out == "invoice:42"


@pytest.mark.asyncio
async def test_depth_1_subagent_cannot_spawn_recursive_subagents():
    reg = CapabilityToolRegistry()

    async def read_doc(args: dict) -> str:
        return "found clause 4.2"

    reg.register(ToolSpec(name="read_doc", description="Read doc", is_mutating=False, fn=read_doc))
    reg.register(ToolSpec(name="subagent_nested", description="Nested", is_mutating=True, fn=read_doc))

    runner = SubagentRunner(registry=reg)
    defn = SubagentDefinition(
        name="doc_investigator",
        description="Read-only document investigator",
        allowed_tools=["read_doc", "subagent_nested"],  # subagent_* must be stripped
        max_turns=3,
        timeout_seconds=10.0,
    )
    res = await runner.run(defn, goal="Check clause 4.2")
    assert "subagent_nested" not in res["allowed_tools"]
    assert res["status"] == "completed"
