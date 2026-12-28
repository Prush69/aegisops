from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from evals.gates import BootstrapPromotionResult, paired_bootstrap_gate


@dataclass
class DistillationExample:
    messages: list[dict[str, str]]
    teacher_model: str
    task_type: str
    schema_valid: bool


class DistillationPipeline:
    """Exports teacher traces into SFT/LoRA JSONL datasets and evaluates base vs. tuned models."""

    @staticmethod
    def build_sft_dataset(
        traces: Sequence[dict[str, Any]],
        out_path: str | Path,
        *,
        require_schema_valid: bool = True,
    ) -> int:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        lines: list[str] = []
        for tr in traces:
            if require_schema_valid and not tr.get("schema_valid", True):
                continue
            msgs = list(tr.get("messages", []))
            output = str(tr.get("output", "")).strip()
            if not msgs or not output:
                continue
            record = {
                "messages": [*msgs, {"role": "assistant", "content": output}],
                "metadata": {
                    "teacher_model": tr.get("model", "gemini-4-argon"),
                    "task_type": tr.get("task_type", "ast_sql_or_ocr"),
                },
            }
            lines.append(json.dumps(record))
            written += 1
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return written

    @staticmethod
    def evaluate_ab(
        base_scores: Sequence[float],
        tuned_scores: Sequence[float],
        *,
        min_improvement: float = 0.05,
    ) -> BootstrapPromotionResult:
        return paired_bootstrap_gate(
            baseline_scores=base_scores,
            candidate_scores=tuned_scores,
            min_improvement=min_improvement,
        )
