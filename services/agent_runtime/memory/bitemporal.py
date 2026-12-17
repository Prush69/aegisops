from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class BiTemporalEdge:
    tenant_id: str
    subject: str
    predicate: str
    obj: str
    valid_from: datetime
    valid_to: datetime | None = None
    created_at: datetime | None = None
    expired_at: datetime | None = None


class BiTemporalGraph:
    """Point-in-time knowledge graph invalidating superseded facts instead of overwriting."""

    def __init__(self) -> None:
        self._edges: list[BiTemporalEdge] = []

    def assert_fact(
        self,
        *,
        tenant_id: str,
        subject: str,
        predicate: str,
        obj: str,
        valid_from: datetime | None = None,
    ) -> BiTemporalEdge:
        now = datetime.now(timezone.utc)
        vf = valid_from or now
        # Invalidate prior active edges for same (tenant_id, subject, predicate)
        for edge in self._edges:
            if (
                edge.tenant_id == tenant_id
                and edge.subject == subject
                and edge.predicate == predicate
                and edge.valid_to is None
            ):
                edge.valid_to = vf
                edge.expired_at = now

        new_edge = BiTemporalEdge(
            tenant_id=tenant_id,
            subject=subject,
            predicate=predicate,
            obj=obj,
            valid_from=vf,
            valid_to=None,
            created_at=now,
        )
        self._edges.append(new_edge)
        return new_edge

    def query_facts(
        self,
        *,
        tenant_id: str,
        subject: str | None = None,
        as_of: datetime | None = None,
    ) -> list[BiTemporalEdge]:
        target_ts = as_of or datetime.now(timezone.utc)
        matches: list[BiTemporalEdge] = []
        for edge in self._edges:
            if edge.tenant_id != tenant_id:
                continue
            if subject is not None and edge.subject != subject:
                continue
            if edge.valid_from <= target_ts and (edge.valid_to is None or target_ts < edge.valid_to):
                matches.append(edge)
        return matches

    def traverse_neighbors(self, tenant_id: str, seed_subject: str, hops: int = 2) -> list[BiTemporalEdge]:
        visited = {seed_subject}
        frontier = {seed_subject}
        collected: list[BiTemporalEdge] = []
        for _ in range(hops):
            next_frontier: set[str] = set()
            for subj in frontier:
                for edge in self.query_facts(tenant_id=tenant_id, subject=subj):
                    collected.append(edge)
                    if edge.obj not in visited:
                        visited.add(edge.obj)
                        next_frontier.add(edge.obj)
            frontier = next_frontier
            if not frontier:
                break
        return collected
