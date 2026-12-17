from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class ParentChunk:
    parent_id: str
    doc_id: str
    heading_path: str
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ChildChunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    heading_path: str
    contextual_header: str
    text: str
    embedding_text: str
    char_start: int
    char_end: int


def chunk_markdown_hierarchical(
    *,
    doc_id: str,
    title: str,
    text: str,
    parent_max_chars: int = 1600,
    child_max_chars: int = 400,
    child_overlap_chars: int = 60,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Split Markdown by headings into ParentChunks, then into overlapping ChildChunks with contextual headers."""
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, str, int, int]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    sec_start = 0
    cursor = 0

    def _current_heading() -> str:
        return " > ".join(h for _, h in heading_stack) if heading_stack else title

    for line in lines:
        m = _HEADING_RE.match(line.strip())
        if m:
            if "".join(buf).strip():
                sections.append((_current_heading(), "".join(buf).strip(), sec_start, cursor))
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            heading_stack = [(lvl, h) for lvl, h in heading_stack if lvl < level]
            heading_stack.append((level, heading_text))
            buf = [line]
            sec_start = cursor
        else:
            buf.append(line)
        cursor += len(line)

    if "".join(buf).strip():
        sections.append((_current_heading(), "".join(buf).strip(), sec_start, cursor))
    if not sections and text.strip():
        sections.append((title, text.strip(), 0, len(text)))

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for s_idx, (h_path, s_text, s_start, s_end) in enumerate(sections):
        # Split oversized sections into bounded parent windows
        p_pos = 0
        while p_pos < len(s_text):
            p_slice = s_text[p_pos : p_pos + parent_max_chars]
            p_id = f"{doc_id}::p{s_idx}_{p_pos}"
            parents.append(
                ParentChunk(
                    parent_id=p_id,
                    doc_id=doc_id,
                    heading_path=h_path,
                    text=p_slice,
                    char_start=s_start + p_pos,
                    char_end=s_start + p_pos + len(p_slice),
                )
            )
            # Carve child chunks inside parent
            c_pos = 0
            step = max(1, child_max_chars - child_overlap_chars)
            while c_pos < len(p_slice):
                c_slice = p_slice[c_pos : c_pos + child_max_chars].strip()
                if c_slice:
                    ctx_header = f"[Doc: {title} | Section: {h_path}]"
                    c_hash = hashlib.sha256(f"{p_id}:{c_pos}:{c_slice}".encode("utf-8")).hexdigest()[:12]
                    children.append(
                        ChildChunk(
                            chunk_id=f"{doc_id}::c_{c_hash}",
                            parent_id=p_id,
                            doc_id=doc_id,
                            heading_path=h_path,
                            contextual_header=ctx_header,
                            text=c_slice,
                            embedding_text=f"{ctx_header}\n{c_slice}",
                            char_start=s_start + p_pos + c_pos,
                            char_end=s_start + p_pos + c_pos + len(c_slice),
                        )
                    )
                if c_pos + child_max_chars >= len(p_slice):
                    break
                c_pos += step
            p_pos += parent_max_chars

    return parents, children
