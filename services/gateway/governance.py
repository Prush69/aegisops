from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class UseCaseRiskRecord:
    use_case_id: str
    name: str
    owner_tenant: str
    risk_tier: str  # low | medium | high
    model_version: str
    pii_blocks: int = 0
    injection_blocks: int = 0
    hitl_overrides: int = 0
    approved_for_prod: bool = False
    updated_at: float = field(default_factory=time.time)


class GovernanceRegistry:
    """Tracks AI use-case risk inventory, guardrail blocks, and HITL overrides."""

    def __init__(self) -> None:
        self._records: dict[str, UseCaseRiskRecord] = {
            "uc_invoice_triage": UseCaseRiskRecord(
                use_case_id="uc_invoice_triage",
                name="Enterprise Invoice OCR & Revenue Analytics",
                owner_tenant="default",
                risk_tier="high",
                model_version="gemini-3.8-flash",
                approved_for_prod=True,
            )
        }

    def register(self, rec: UseCaseRiskRecord) -> UseCaseRiskRecord:
        self._records[rec.use_case_id] = rec
        return rec

    def record_event(self, use_case_id: str, *, pii_block: bool = False, injection_block: bool = False, hitl_override: bool = False) -> None:
        rec = self._records.get(use_case_id)
        if not rec:
            return
        if pii_block:
            rec.pii_blocks += 1
        if injection_block:
            rec.injection_blocks += 1
        if hitl_override:
            rec.hitl_overrides += 1
        rec.updated_at = time.time()

    def list_use_cases(self) -> list[dict[str, Any]]:
        return [r.__dict__ for r in self._records.values()]
