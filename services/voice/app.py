from __future__ import annotations

import base64
import uuid
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from services.voice.pipeline import BargeInController, VoicePipeline, VoiceSessionState


class HandoffRequest(BaseModel):
    tenant_id: str
    session_id: str
    reason: str
    history: list[dict[str, str]] = []


def create_voice_app(pipeline: VoicePipeline | None = None) -> FastAPI:
    app = FastAPI(title="AegisOps Voice Runtime", version="0.1.0")
    voice_pipeline = pipeline or VoicePipeline()
    app.state.pipeline = voice_pipeline

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "voice"}

    @app.post("/v1/voice/handoff")
    async def create_handoff(req: HandoffRequest) -> dict[str, Any]:
        sess = VoiceSessionState(session_id=req.session_id, tenant_id=req.tenant_id, history=req.history)
        brief = voice_pipeline.build_handoff_brief(sess, req.reason)
        return brief.__dict__

    @app.websocket("/ws/voice")
    async def voice_ws(ws: WebSocket) -> None:
        await ws.accept()
        session = VoiceSessionState(session_id=f"vs_{uuid.uuid4().hex[:8]}", tenant_id="default")
        barge_in = BargeInController()
        try:
            while True:
                msg = await ws.receive_json()
                msg_type = msg.get("type", "utterance")
                if msg_type == "init":
                    session.tenant_id = str(msg.get("tenant_id", "default"))
                    await ws.send_json({"type": "ready", "session_id": session.session_id})
                    continue
                if msg_type == "barge_in":
                    flushed = barge_in.flush()
                    await ws.send_json({"type": "flushed", "flushed_chunks": flushed, "flush_ms": barge_in.last_flush_ms})
                    continue

                audio_b64 = msg.get("audio_base64")
                audio_bytes = base64.b64decode(audio_b64) if audio_b64 else None
                res = await voice_pipeline.handle_utterance(
                    session,
                    barge_in,
                    transcript_override=msg.get("transcript"),
                    audio_bytes=audio_bytes,
                )
                await ws.send_json({"type": "turn_result", **res})
        except WebSocketDisconnect:
            return

    return app
