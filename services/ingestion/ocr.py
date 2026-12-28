from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class OCRField:
    name: str
    value: Any
    confidence: float
    bbox: list[int]  # [x1, y1, x2, y2] in 0..1000 normalized coordinates
    page: int = 1


@dataclass
class OCRResult:
    doc_id: str
    tenant_id: str
    artifact_path: str
    fields: list[OCRField]
    needs_hitl: bool
    low_confidence_fields: list[str] = field(default_factory=list)


class HITLReviewQueue:
    """In-memory / persistent-ready queue for low-confidence OCR and high-stakes reviews."""

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}

    def enqueue(self, *, tenant_id: str, item_type: str, doc_id: str, payload: dict[str, Any]) -> str:
        review_id = f"rev_{uuid.uuid4().hex[:10]}"
        self._items[review_id] = {
            "review_id": review_id,
            "tenant_id": tenant_id,
            "item_type": item_type,
            "doc_id": doc_id,
            "payload": payload,
            "status": "pending",
            "resolution": None,
        }
        return review_id

    def list_pending(self, tenant_id: str) -> list[dict[str, Any]]:
        return [
            item
            for item in self._items.values()
            if item["tenant_id"] == tenant_id and item["status"] == "pending"
        ]

    def resolve(self, review_id: str, tenant_id: str, approved: bool, corrected_fields: dict[str, Any] | None = None) -> dict[str, Any]:
        item = self._items.get(review_id)
        if not item or item["tenant_id"] != tenant_id:
            raise KeyError(f"Review item {review_id} not found for tenant {tenant_id}")
        item["status"] = "approved" if approved else "rejected"
        item["resolution"] = {"approved": approved, "corrected_fields": corrected_fields or {}}
        return item


class GeminiVisionOCR:
    """Multimodal Gemini Vision OCR extracting structured fields + bounding boxes."""

    def __init__(
        self,
        artifact_dir: str = "data/artifacts",
        confidence_threshold: float = 0.85,
        hitl_queue: HITLReviewQueue | None = None,
        api_key: str | None = None,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = confidence_threshold
        self.hitl_queue = hitl_queue or HITLReviewQueue()
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")

    def _save_artifact(self, tenant_id: str, doc_id: str, filename: str, raw_bytes: bytes) -> str:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)
        target_dir = self.artifact_dir / tenant_id / doc_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / safe_name
        target.write_bytes(raw_bytes)
        return str(target)

    @staticmethod
    def parse_structured_fields(raw_json: str | dict[str, Any]) -> list[OCRField]:
        data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
        fields: list[OCRField] = []
        for item in data.get("fields", []):
            bbox = item.get("bbox", [0, 0, 0, 0])
            if len(bbox) != 4:
                raise ValueError(f"Invalid bounding box for {item.get('name')}: {bbox}")
            fields.append(
                OCRField(
                    name=str(item["name"]),
                    value=item["value"],
                    confidence=float(item.get("confidence", 0.0)),
                    bbox=[int(c) for c in bbox],
                    page=int(item.get("page", 1)),
                )
            )
        return fields

    async def extract_document(
        self,
        *,
        tenant_id: str,
        filename: str,
        content_bytes: bytes,
        mime_type: str = "image/png",
        model_override_json: str | None = None,
    ) -> OCRResult:
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        artifact_path = self._save_artifact(tenant_id, doc_id, filename, content_bytes)

        if model_override_json is not None:
            fields = self.parse_structured_fields(model_override_json)
        elif self.api_key:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.api_key)
            prompt = (
                "Extract invoice/contract fields as JSON: "
                '{"fields":[{"name":"...","value":"...","confidence":0.95,"bbox":[x1,y1,x2,y2],"page":1}]}. '
                "Coordinates must be normalized 0-1000."
            )
            resp = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=[
                    types.Part.from_bytes(data=content_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            fields = self.parse_structured_fields(resp.text or '{"fields": []}')
        else:
            fields = []

        low_conf = [f.name for f in fields if f.confidence < self.confidence_threshold]
        needs_hitl = len(low_conf) > 0
        if needs_hitl:
            self.hitl_queue.enqueue(
                tenant_id=tenant_id,
                item_type="ocr_low_confidence",
                doc_id=doc_id,
                payload={
                    "artifact_path": artifact_path,
                    "low_confidence_fields": low_conf,
                    "fields": [f.__dict__ for f in fields],
                },
            )
        return OCRResult(
            doc_id=doc_id,
            tenant_id=tenant_id,
            artifact_path=artifact_path,
            fields=fields,
            needs_hitl=needs_hitl,
            low_confidence_fields=low_conf,
        )
