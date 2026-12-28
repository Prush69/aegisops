from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from services.voice.providers import GeminiSTTAdapter, GeminiTTSAdapter, STTProvider, TTSProvider
from services.voice.vad import SemanticTurnDetector, SileroVADAdapter, TurnDecision


@dataclass
class WarmHandoffBrief:
    tenant_id: str
    session_id: str
    reason: str
    transcript_summary: str
    turns_count: int
    recommended_action: str


class BargeInController:
    """Manages outbound TTS audio chunk queue with <100ms barge-in flush."""

    def __init__(self) -> None:
        self.outbound_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.is_speaking: bool = False
        self.last_flush_ms: float = 0.0

    async def enqueue_audio(self, chunk: bytes) -> None:
        self.is_speaking = True
        await self.outbound_queue.put(chunk)

    def flush(self) -> int:
        t0 = time.perf_counter()
        flushed = 0
        while not self.outbound_queue.empty():
            try:
                self.outbound_queue.get_nowait()
                flushed += 1
            except asyncio.QueueEmpty:
                break
        self.is_speaking = False
        self.last_flush_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return flushed


@dataclass
class VoiceSessionState:
    session_id: str
    tenant_id: str
    flow_name: str = "enterprise_support"
    history: list[dict[str, str]] = field(default_factory=list)
    escalated: bool = False


class VoicePipeline:
    """End-to-end streaming voice pipeline: Silero VAD -> STT -> Turn Detector -> Agent -> TTS."""

    def __init__(
        self,
        stt: STTProvider | None = None,
        tts: TTSProvider | None = None,
        flows_path: str | Path | None = None,
    ) -> None:
        self.vad = SileroVADAdapter()
        self.turn_detector = SemanticTurnDetector()
        self.stt = stt or GeminiSTTAdapter()
        self.tts = tts or GeminiTTSAdapter()
        path = Path(flows_path) if flows_path else Path(__file__).with_name("flows.yaml")
        self.flows: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")).get("flows", {})

    def build_handoff_brief(self, session: VoiceSessionState, reason: str) -> WarmHandoffBrief:
        recent = " | ".join(f"{m['role']}: {m['text']}" for m in session.history[-4:])
        return WarmHandoffBrief(
            tenant_id=session.tenant_id,
            session_id=session.session_id,
            reason=reason,
            transcript_summary=recent or "No prior turns",
            turns_count=len(session.history),
            recommended_action="Connect to Tier-2 specialist with full transcript context",
        )

    async def handle_utterance(
        self,
        session: VoiceSessionState,
        barge_in: BargeInController,
        *,
        transcript_override: str | None = None,
        audio_bytes: bytes | None = None,
        agent_reply_fn=None,
    ) -> dict[str, Any]:
        text = transcript_override
        if text is None:
            text = await self.stt.transcribe(audio_bytes or b"")

        decision = self.turn_detector.classify(text, agent_currently_speaking=barge_in.is_speaking)
        if decision == TurnDecision.BACKCHANNEL or decision == TurnDecision.SILENCE:
            return {"decision": decision.value, "flushed_chunks": 0, "reply_text": "", "audio_bytes_len": 0}

        flushed = 0
        if decision == TurnDecision.BARGE_IN:
            flushed = barge_in.flush()

        session.history.append({"role": "user", "text": text})
        flow_cfg = self.flows.get(session.flow_name, {})
        escalation_terms = flow_cfg.get("escalation_intents", [])
        if any(term.replace("_", " ") in text.lower() or "human" in text.lower() for term in escalation_terms):
            session.escalated = True
            brief = self.build_handoff_brief(session, reason="Caller requested human / escalation intent")
            reply = "I am transferring you to a specialist now with a full summary of our conversation."
            session.history.append({"role": "assistant", "text": reply})
            audio = await self.tts.synthesize(reply)
            await barge_in.enqueue_audio(audio)
            return {
                "decision": decision.value,
                "flushed_chunks": flushed,
                "flush_ms": barge_in.last_flush_ms,
                "reply_text": reply,
                "audio_bytes_len": len(audio),
                "handoff_brief": brief.__dict__,
            }

        if agent_reply_fn is not None:
            reply = await agent_reply_fn(text, session)
        else:
            reply = f"AegisOps received: {text}"
        session.history.append({"role": "assistant", "text": reply})
        audio = await self.tts.synthesize(reply)
        await barge_in.enqueue_audio(audio)
        return {
            "decision": decision.value,
            "flushed_chunks": flushed,
            "flush_ms": barge_in.last_flush_ms,
            "reply_text": reply,
            "audio_bytes_len": len(audio),
        }
