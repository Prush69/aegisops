import json
import pytest

from services.ingestion.ocr import GeminiVisionOCR, HITLReviewQueue


@pytest.mark.asyncio
async def test_ocr_extracts_bboxes_saves_artifact_and_routes_low_conf_to_hitl(tmp_path):
    hitl = HITLReviewQueue()
    ocr = GeminiVisionOCR(
        artifact_dir=str(tmp_path / "artifacts"),
        confidence_threshold=0.85,
        hitl_queue=hitl,
        api_key="",
    )
    payload = json.dumps(
        {
            "fields": [
                {"name": "invoice_number", "value": "INV-2026-009", "confidence": 0.98, "bbox": [100, 120, 320, 160], "page": 1},
                {"name": "total_amount", "value": "14950.00", "confidence": 0.62, "bbox": [650, 800, 890, 850], "page": 1},
            ]
        }
    )
    res = await ocr.extract_document(
        tenant_id="tenant_a",
        filename="invoice_9.png",
        content_bytes=b"fake-png-bytes",
        model_override_json=payload,
    )
    assert res.needs_hitl is True
    assert res.low_confidence_fields == ["total_amount"]
    assert res.fields[0].bbox == [100, 120, 320, 160]

    pending = hitl.list_pending("tenant_a")
    assert len(pending) == 1
    assert hitl.list_pending("tenant_b") == []

    resolved = hitl.resolve(pending[0]["review_id"], "tenant_a", approved=True, corrected_fields={"total_amount": "14950.00"})
    assert resolved["status"] == "approved"
