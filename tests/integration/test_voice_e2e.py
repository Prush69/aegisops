from fastapi.testclient import TestClient

from services.voice.app import create_voice_app
from services.voice.pipeline import VoicePipeline
from services.voice.providers import GeminiSTTAdapter, GeminiTTSAdapter


def test_voice_websocket_streaming_and_barge_in():
    pipeline = VoicePipeline(stt=GeminiSTTAdapter(api_key=""), tts=GeminiTTSAdapter(api_key=""))
    app = create_voice_app(pipeline=pipeline)
    client = TestClient(app)

    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "init", "tenant_id": "tenant_a"})
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_json({"type": "utterance", "transcript": "Check my enterprise invoice status"})
        turn = ws.receive_json()
        assert turn["type"] == "turn_result"
        assert turn["audio_bytes_len"] > 0

        ws.send_json({"type": "barge_in"})
        flushed = ws.receive_json()
        assert flushed["type"] == "flushed"
        assert flushed["flushed_chunks"] == 1
        assert flushed["flush_ms"] < 100.0
