from __future__ import annotations

from collections import deque
from datetime import datetime

from services.agent_runtime.memory.bitemporal import BiTemporalGraph


class TieredMemoryManager:
    """3-tier agent memory: pinned MemGPT Core blocks + bounded episodic buffer + bi-temporal graph."""

    def __init__(self, episodic_limit: int = 20) -> None:
        self._episodic_limit = episodic_limit
        self._core: dict[tuple[str, str], dict[str, str]] = {}
        self._episodes: dict[tuple[str, str], deque[str]] = {}
        self.graph = BiTemporalGraph()

    def set_core_block(self, tenant_id: str, entity_id: str, key: str, value: str) -> None:
        self._core.setdefault((tenant_id, entity_id), {})[key] = value

    def append_episode(self, tenant_id: str, entity_id: str, note: str) -> None:
        buf = self._episodes.get((tenant_id, entity_id))
        if buf is None:
            buf = deque(maxlen=self._episodic_limit)
            self._episodes[(tenant_id, entity_id)] = buf
        buf.append(note)

    def assert_entity_fact(
        self,
        tenant_id: str,
        subject: str,
        predicate: str,
        obj: str,
        valid_from: datetime | None = None,
    ) -> None:
        self.graph.assert_fact(
            tenant_id=tenant_id,
            subject=subject,
            predicate=predicate,
            obj=obj,
            valid_from=valid_from,
        )

    def render_memory_context(self, tenant_id: str, entity_id: str) -> str:
        sections: list[str] = []
        core = self._core.get((tenant_id, entity_id), {})
        if core:
            lines = [f"- {k}: {v}" for k, v in sorted(core.items())]
            sections.append("### Core Memory\n" + "\n".join(lines))

        facts = self.graph.query_facts(tenant_id=tenant_id, subject=entity_id)
        if facts:
            lines = [f"- {f.subject} {f.predicate}: {f.obj}" for f in facts]
            sections.append("### Active Entity Facts\n" + "\n".join(lines))

        ep = self._episodes.get((tenant_id, entity_id))
        if ep:
            sections.append("### Recent Episodes\n" + "\n".join(f"- {item}" for item in ep))

        return "\n\n".join(sections)
