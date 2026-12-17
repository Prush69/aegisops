from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any

from services.agent_runtime.rag.chunker import ChildChunk, ParentChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


@dataclass
class StoredChild:
    chunk: ChildChunk
    tenant_id: str
    allowed_roles: set[str]
    embedding: list[float]
    tokens: list[str] = field(default_factory=list)


class HybridVectorStore:
    """Content-addressed hybrid dense + BM25 store with Qdrant-compatible ACL payload filtering."""

    def __init__(self, qdrant_client=None, collection_name: str = "aegisops_chunks") -> None:
        self._qdrant = qdrant_client
        self._collection = collection_name
        self._doc_hashes: dict[tuple[str, str], str] = {}
        self._parents: dict[tuple[str, str], ParentChunk] = {}
        self._children: dict[tuple[str, str], list[StoredChild]] = {}

    def content_hash(self, text: str, allowed_roles: list[str]) -> str:
        payload = f"{text}|roles={','.join(sorted(allowed_roles))}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def is_unchanged(self, tenant_id: str, doc_id: str, content_hash: str) -> bool:
        return self._doc_hashes.get((tenant_id, doc_id)) == content_hash

    def upsert_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        content_hash: str,
        allowed_roles: list[str],
        parents: list[ParentChunk],
        children: list[ChildChunk],
        embeddings: list[list[float]],
    ) -> None:
        self.delete_document(tenant_id, doc_id)
        self._doc_hashes[(tenant_id, doc_id)] = content_hash
        for p in parents:
            self._parents[(tenant_id, p.parent_id)] = p
        role_set = set(allowed_roles)
        stored = [
            StoredChild(
                chunk=c,
                tenant_id=tenant_id,
                allowed_roles=role_set,
                embedding=emb,
                tokens=_tokenize(c.embedding_text),
            )
            for c, emb in zip(children, embeddings)
        ]
        self._children[(tenant_id, doc_id)] = stored

    def delete_document(self, tenant_id: str, doc_id: str) -> bool:
        existed = (tenant_id, doc_id) in self._doc_hashes or (tenant_id, doc_id) in self._children
        self._doc_hashes.pop((tenant_id, doc_id), None)
        removed_children = self._children.pop((tenant_id, doc_id), [])
        for sc in removed_children:
            self._parents.pop((tenant_id, sc.chunk.parent_id), None)
        return existed

    def _filtered_children(self, tenant_id: str, role: str) -> list[StoredChild]:
        out: list[StoredChild] = []
        for (tid, _), items in self._children.items():
            if tid != tenant_id:
                continue
            for item in items:
                if role == "admin" or role in item.allowed_roles:
                    out.append(item)
        return out

    def search_dense(self, tenant_id: str, role: str, query_emb: list[float], top_k: int = 25) -> list[tuple[StoredChild, float]]:
        candidates = self._filtered_children(tenant_id, role)
        scored = [(item, cosine_sim(query_emb, item.embedding)) for item in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search_bm25(self, tenant_id: str, role: str, query: str, top_k: int = 25) -> list[tuple[StoredChild, float]]:
        candidates = self._filtered_children(tenant_id, role)
        if not candidates:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(candidates)
        avg_dl = sum(len(c.tokens) for c in candidates) / max(1, n_docs)
        df: dict[str, int] = {}
        for c in candidates:
            for t in set(c.tokens):
                df[t] = df.get(t, 0) + 1

        k1, b = 1.5, 0.75
        scored: list[tuple[StoredChild, float]] = []
        for c in candidates:
            dl = len(c.tokens)
            tf_map: dict[str, int] = {}
            for t in c.tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_tokens:
                if qt not in tf_map:
                    continue
                n_qi = df.get(qt, 0)
                idf = math.log((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                tf = tf_map[qt]
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                score += idf * (tf * (k1 + 1.0)) / max(1e-9, denom)
            if score > 0.0:
                scored.append((c, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_parent(self, tenant_id: str, parent_id: str) -> ParentChunk | None:
        return self._parents.get((tenant_id, parent_id))
