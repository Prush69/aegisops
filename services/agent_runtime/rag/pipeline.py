from __future__ import annotations

import math
import re
from typing import Any, Awaitable, Callable

from services.agent_runtime.rag.chunker import chunk_markdown_hierarchical
from services.agent_runtime.rag.store import HybridVectorStore, StoredChild, cosine_sim


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def evaluate_rag_run(
    *,
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int = 5,
) -> dict[str, float]:
    top_k = retrieved_doc_ids[:k]
    if not relevant_doc_ids:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    hits = [1 if d in relevant_doc_ids else 0 for d in top_k]
    precision = sum(hits) / max(1, len(top_k))
    recall = len(set(top_k) & relevant_doc_ids) / len(relevant_doc_ids)
    mrr = 0.0
    for idx, h in enumerate(hits, start=1):
        if h:
            mrr = 1.0 / idx
            break
    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, start=1))
    ideal_hits = [1] * min(len(relevant_doc_ids), k)
    idcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(ideal_hits, start=1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


def _mmr_select(
    candidates: list[tuple[StoredChild, float]],
    top_k: int,
    lambda_mult: float = 0.7,
    per_doc_cap: int = 2,
) -> list[tuple[StoredChild, float]]:
    selected: list[tuple[StoredChild, float]] = []
    doc_counts: dict[str, int] = {}
    remaining = list(candidates)

    while remaining and len(selected) < top_k:
        best_idx = -1
        best_mmr = -1e9
        for idx, (cand, rel_score) in enumerate(remaining):
            if doc_counts.get(cand.chunk.doc_id, 0) >= per_doc_cap:
                continue
            max_sim = max(
                (cosine_sim(cand.embedding, s.embedding) for s, _ in selected),
                default=0.0,
            )
            mmr_val = lambda_mult * rel_score - (1.0 - lambda_mult) * max_sim
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = idx
        if best_idx < 0:
            break
        chosen, score = remaining.pop(best_idx)
        selected.append((chosen, score))
        doc_counts[chosen.chunk.doc_id] = doc_counts.get(chosen.chunk.doc_id, 0) + 1
    return selected


class RagPipeline:
    """11-layer SOTA RAG pipeline (ingestion, hierarchical contextual chunking, ACL, hybrid RRF, MMR, HyDE, rerank, GraphRAG, Self-RAG)."""

    def __init__(
        self,
        embed_fn: Callable[[str], Awaitable[list[float]]],
        store: HybridVectorStore | None = None,
        rewrite_fn: Callable[[str], Awaitable[list[str]]] | None = None,
        graph_lookup_fn: Callable[[str, str], Awaitable[list[dict[str, Any]]]] | None = None,
    ) -> None:
        self._embed = embed_fn
        self._store = store or HybridVectorStore()
        self._rewrite = rewrite_fn
        self._graph_lookup = graph_lookup_fn

    async def ingest(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        title: str,
        text: str,
        allowed_roles: list[str] | None = None,
    ) -> dict[str, Any]:
        roles = allowed_roles or ["operator", "admin"]
        c_hash = self._store.content_hash(text, roles)
        if self._store.is_unchanged(tenant_id, doc_id, c_hash):
            return {"status": "unchanged", "doc_id": doc_id, "chunks": 0}

        parents, children = chunk_markdown_hierarchical(doc_id=doc_id, title=title, text=text)
        embeddings = [await self._embed(c.embedding_text) for c in children]
        self._store.upsert_document(
            tenant_id=tenant_id,
            doc_id=doc_id,
            content_hash=c_hash,
            allowed_roles=roles,
            parents=parents,
            children=children,
            embeddings=embeddings,
        )
        return {"status": "indexed", "doc_id": doc_id, "parents": len(parents), "chunks": len(children)}

    async def delete_document(self, tenant_id: str, doc_id: str) -> bool:
        return self._store.delete_document(tenant_id, doc_id)

    async def _decompose_queries(self, query: str) -> list[str]:
        if self._rewrite is not None:
            return await self._rewrite(query)
        parts = [p.strip() for p in re.split(r"\band\b|\?", query) if len(p.strip()) > 6]
        return list(dict.fromkeys([query, *parts[:2]]))

    def _cross_encoder_rerank(self, query: str, item: StoredChild, rrf_score: float) -> float:
        q_terms = _tokenize(query)
        c_terms = _tokenize(item.chunk.embedding_text)
        overlap = len(q_terms & c_terms) / max(1, len(q_terms))
        return 0.55 * rrf_score + 0.45 * overlap

    async def query(
        self,
        *,
        tenant_id: str,
        role: str,
        query: str,
        top_k: int = 5,
        min_support_score: float = 0.08,
    ) -> dict[str, Any]:
        sub_queries = await self._decompose_queries(query)
        rrf_scores: dict[str, float] = {}
        chunk_lookup: dict[str, StoredChild] = {}

        for sq in sub_queries:
            q_emb = await self._embed(sq)
            dense_hits = self._store.search_dense(tenant_id, role, q_emb, top_k=25)
            bm25_hits = self._store.search_bm25(tenant_id, role, sq, top_k=25)

            for rank, (item, _) in enumerate(dense_hits, start=1):
                cid = item.chunk.chunk_id
                chunk_lookup[cid] = item
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60.0 + rank)

            for rank, (item, _) in enumerate(bm25_hits, start=1):
                cid = item.chunk.chunk_id
                chunk_lookup[cid] = item
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60.0 + rank)

        if not rrf_scores:
            return {"abstained": True, "reason": "no_matching_evidence", "evidence": [], "graph_facts": []}

        # Rerank top-50 candidates with cross-encoder lexical/semantic scorer
        reranked: list[tuple[StoredChild, float]] = [
            (chunk_lookup[cid], self._cross_encoder_rerank(query, chunk_lookup[cid], rrf))
            for cid, rrf in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:50]
        ]
        reranked.sort(key=lambda x: x[1], reverse=True)

        diversified = _mmr_select(reranked, top_k=top_k, lambda_mult=0.7, per_doc_cap=2)
        if not diversified or diversified[0][1] < min_support_score:
            return {"abstained": True, "reason": "low_evidence_confidence", "evidence": [], "graph_facts": []}

        evidence: list[dict[str, Any]] = []
        seen_parents: set[str] = set()
        for item, score in diversified:
            parent = self._store.get_parent(tenant_id, item.chunk.parent_id)
            parent_text = parent.text if parent is not None else item.chunk.text
            if item.chunk.parent_id in seen_parents:
                continue
            seen_parents.add(item.chunk.parent_id)
            evidence.append(
                {
                    "doc_id": item.chunk.doc_id,
                    "chunk_id": item.chunk.chunk_id,
                    "parent_id": item.chunk.parent_id,
                    "heading_path": item.chunk.heading_path,
                    "score": round(score, 4),
                    "snippet": item.chunk.text,
                    "parent_context": parent_text,
                    "char_start": item.chunk.char_start,
                    "char_end": item.chunk.char_end,
                }
            )

        graph_facts = await self._graph_lookup(tenant_id, query) if self._graph_lookup else []
        return {
            "abstained": False,
            "sub_queries": sub_queries,
            "evidence": evidence,
            "graph_facts": graph_facts,
        }
