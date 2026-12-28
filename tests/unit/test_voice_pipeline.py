import struct
import pytest

from services.voice.pipeline import BargeInController, VoicePipeline, VoiceSessionState
from services.voice.providers import GeminiSTTAdapter, GeminiTTSAdapter
from services.voice.vad import SileroVADAdapter, TurnDecision


def test_silero_vad_and_backchannel_vs_barge_in():
    vad = SileroVADAdapter(speech_threshold=0.2)
    silence = struct.pack("<100h", *([0] * 100))
    speech = struct.pack("<100h", *([8000] * 100))
    assert vad.is_speech(silence) is False
    assert vad.is_speech(speech) is True

    pipeline = VoicePipeline(stt=GeminiSTTAdapter(api_key=""), tts=GeminiTTSAdapter(api_key=""))
    assert pipeline.turn_detector.classify("uh-huh", agent_currently_speaking=True) == TurnDecision.BACKCHANNEL
    assert pipeline.turn_detector.classify("Wait, stop that!", agent_currently_speaking=True) == TurnDecision.BARGE_IN


@pytest.mark.asyncio
async def test_barge_in_flushes_under_100ms_and_warm_handoff():
    pipeline = VoicePipeline(stt=GeminiSTTAdapter(api_key=""), tts=GeminiTTSAdapter(api_key=""))
    sess = VoiceSessionState(session_id="vs_1", tenant_id="tenant_a")
    barge_in = BargeInController()
    await barge_in.enqueue_audio(b"chunk1")
    await barge_in.enqueue_audio(b"chunk2")

    res = await pipeline.handle_utterance(
        sess,
        barge_in,
        transcript_override="Please connect me to a human agent for this refund dispute",
    )
    assert res["decision"] == "barge_in"
    assert res["flushed_chunks"] == 2
    assert res["flush_ms"] < 100.0
    assert "handoff_brief" in res
    assert res["handoff_brief"]["tenant_id"] == "tenant_a"
