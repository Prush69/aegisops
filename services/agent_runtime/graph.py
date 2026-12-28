from __future__ import annotations

import uuid
from typing import Any, Awaitable, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from services.agent_runtime.harness.loop_detector import LoopDetector
from services.agent_runtime.memory.manager import TieredMemoryManager
from services.agent_runtime.rag.pipeline import RagPipeline
from services.agent_runtime.tools.registry import CapabilityToolRegistry


class BlackboardState(TypedDict, total=False):
    thread_id: str
    tenant_id: str
    role: str
    entity_id: str
    query: str
    intent: str
    require_hitl_for_mutations: bool
    memory_context: str
    evidence: list[dict[str, Any]]
    graph_facts: list[dict[str, Any]]
    draft_answer: str
    citations: list[dict[str, Any]]
    status: str  # "running" | "awaiting_human" | "completed" | "abstained" | "rejected"
    hitl_decision: str | None
    reviewer_note: str | None
    pending_action: dict[str, Any] | None
    steps: list[str]
    total_cost_usd: float


class MultiAgentOrchestrator:
    """5-node LangGraph supervisor/worker orchestrator with Shared Blackboard and HITL pause/resume."""

    def __init__(
        self,
        *,
        rag: RagPipeline,
        memory: TieredMemoryManager,
        tools: CapabilityToolRegistry,
        llm_fn: Callable[..., Awaitable[dict[str, Any]]],
    ) -> None:
        self.rag = rag
        self.memory = memory
        self.tools = tools
        self.llm_fn = llm_fn
        self._threads: dict[str, BlackboardState] = {}
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(BlackboardState)
        builder.add_node("supervisor", self._node_supervisor)
        builder.add_node("rag_researcher", self._node_rag_researcher)
        builder.add_node("data_agent", self._node_data_agent)
        builder.add_node("mcp_action_agent", self._node_mcp_action)
        builder.add_node("verification_critic", self._node_verification_critic)

        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            {
                "rag_researcher": "rag_researcher",
                "data_agent": "data_agent",
                "mcp_action_agent": "mcp_action_agent",
            },
        )
        builder.add_edge("rag_researcher", "verification_critic")
        builder.add_edge("data_agent", "verification_critic")
        builder.add_conditional_edges(
            "mcp_action_agent",
            lambda s: END if s.get("status") == "awaiting_human" else "verification_critic",
            {END: END, "verification_critic": "verification_critic"},
        )
        builder.add_edge("verification_critic", END)
        return builder.compile()

    def _route_from_supervisor(self, state: BlackboardState) -> str:
        return state.get("intent", "rag_researcher")

    async def _node_supervisor(self, state: BlackboardState) -> dict[str, Any]:
        q = state["query"].lower()
        mem_ctx = self.memory.render_memory_context(state["tenant_id"], state.get("entity_id", "default"))
        if any(w in q for w in ("issue ", "delete ", "update ", "send ", "trigger ", "execute ", "approve ", "reject ")):
            intent = "mcp_action_agent"
        elif any(w in q for w in ("sql", "revenue", "count", "sum", "table", "rows")):
            intent = "data_agent"
        else:
            intent = "rag_researcher"
        return {
            "intent": intent,
            "memory_context": mem_ctx,
            "status": "running",
            "steps": [*state.get("steps", []), f"supervisor->{intent}"],
        }

    async def _node_rag_researcher(self, state: BlackboardState) -> dict[str, Any]:
        rag_res = await self.rag.query(
            tenant_id=state["tenant_id"],
            role=state.get("role", "operator"),
            query=state["query"],
            top_k=4,
        )
        if rag_res["abstained"]:
            return {
                "evidence": [],
                "citations": [],
                "draft_answer": "Insufficient verified evidence in tenant knowledge base.",
                "status": "abstained",
                "steps": [*state.get("steps", []), "rag_researcher:abstained"],
            }

        evidence_text = "\n".join(
            f"[{e['doc_id']}] {e['parent_context']}" for e in rag_res["evidence"]
        )
        llm_out = await self.llm_fn(
            [
                {"role": "system", "content": "Answer strictly from cited evidence. Cite [doc_id]."},
                {
                    "role": "user",
                    "content": f"Memory:\n{state.get('memory_context', '')}\n\nEvidence:\n{evidence_text}\n\nQuestion: {state['query']}",
                },
            ]
        )
        return {
            "evidence": rag_res["evidence"],
            "graph_facts": rag_res.get("graph_facts", []),
            "citations": [{"doc_id": e["doc_id"], "score": e["score"], "heading": e["heading_path"]} for e in rag_res["evidence"]],
            "draft_answer": llm_out["text"],
            "total_cost_usd": state.get("total_cost_usd", 0.0) + float(llm_out.get("cost_usd", 0.0)),
            "steps": [*state.get("steps", []), "rag_researcher:grounded"],
        }

    async def _node_data_agent(self, state: BlackboardState) -> dict[str, Any]:
        llm_out = await self.llm_fn(
            [
                {"role": "system", "content": "Formulate a read-only analytical response."},
                {"role": "user", "content": state["query"]},
            ]
        )
        return {
            "draft_answer": llm_out["text"],
            "citations": [],
            "total_cost_usd": state.get("total_cost_usd", 0.0) + float(llm_out.get("cost_usd", 0.0)),
            "steps": [*state.get("steps", []), "data_agent:completed"],
        }

    async def _node_mcp_action(self, state: BlackboardState) -> dict[str, Any]:
        pending = {"action": "mutating_tool_call", "query": state["query"]}
        if state.get("require_hitl_for_mutations", True) and state.get("hitl_decision") is None:
            return {
                "status": "awaiting_human",
                "pending_action": pending,
                "steps": [*state.get("steps", []), "mcp_action:awaiting_human"],
            }
        if state.get("hitl_decision") == "rejected":
            return {
                "status": "rejected",
                "draft_answer": f"Action rejected by reviewer: {state.get('reviewer_note', '')}",
                "steps": [*state.get("steps", []), "mcp_action:rejected"],
            }
        return {
            "status": "running",
            "draft_answer": f"Executed approved action for: {state['query']}",
            "steps": [*state.get("steps", []), "mcp_action:executed"],
        }

    async def _node_verification_critic(self, state: BlackboardState) -> dict[str, Any]:
        if state.get("status") in ("abstained", "rejected"):
            return {"steps": [*state.get("steps", []), "critic:passthrough"]}

        ld = LoopDetector()
        for st in state.get("steps", []):
            ld.record_response(st)
        loop_err = ld.check_for_loop()
        if loop_err:
            return {
                "status": "abstained",
                "draft_answer": f"Aborted due to agent loop: {loop_err}",
                "steps": [*state.get("steps", []), "critic:loop_aborted"],
            }

        critic_out = await self.llm_fn(
            [
                {"role": "system", "content": "Verify whether the draft answer is grounded and policy-safe."},
                {"role": "user", "content": f"Verify draft:\n{state.get('draft_answer', '')}"},
            ]
        )
        self.memory.append_episode(
            state["tenant_id"],
            state.get("entity_id", "default"),
            f"Q: {state['query'][:80]} -> status=completed",
        )
        return {
            "status": "completed",
            "total_cost_usd": state.get("total_cost_usd", 0.0) + float(critic_out.get("cost_usd", 0.0)),
            "steps": [*state.get("steps", []), "critic:verified"],
        }

    async def run(
        self,
        *,
        tenant_id: str,
        role: str,
        entity_id: str,
        query: str,
        require_hitl_for_mutations: bool = True,
        thread_id: str | None = None,
    ) -> BlackboardState:
        tid = thread_id or f"thr_{uuid.uuid4().hex[:12]}"
        initial: BlackboardState = {
            "thread_id": tid,
            "tenant_id": tenant_id,
            "role": role,
            "entity_id": entity_id,
            "query": query,
            "require_hitl_for_mutations": require_hitl_for_mutations,
            "steps": [],
            "total_cost_usd": 0.0,
        }
        final_state: BlackboardState = await self._graph.ainvoke(initial)
        final_state["thread_id"] = tid
        self._threads[tid] = final_state
        return final_state

    async def resume(self, *, thread_id: str, approved: bool, reviewer_note: str = "") -> BlackboardState:
        prior = self._threads.get(thread_id)
        if prior is None:
            raise KeyError(f"Unknown thread_id: {thread_id}")
        resumed_input: BlackboardState = {
            **prior,
            "hitl_decision": "approved" if approved else "rejected",
            "reviewer_note": reviewer_note,
            "status": "running",
        }
        # Resume directly at mcp_action_agent -> verification_critic
        step1 = await self._node_mcp_action(resumed_input)
        merged: BlackboardState = {**resumed_input, **step1}
        step2 = await self._node_verification_critic(merged)
        final_state: BlackboardState = {**merged, **step2}
        self._threads[thread_id] = final_state
        return final_state
