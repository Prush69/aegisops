from __future__ import annotations

import os
from abc import ABC, abstractmethod


class STTProvider(ABC):
    name: str

    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str: ...


class TTSProvider(ABC):
    name: str

    @abstractmethod
    async def synthesize(self, text: str, voice: str = "Kore") -> bytes: ...


class GeminiSTTAdapter(STTProvider):
    name = "gemini-3.5-transcribe"

    def __init__(self, api_key: str | None = None, model: str = "gemini-3.5-transcribe") -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.model = model

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        if not self.api_key:
            return "[mock-stt] empty api key"
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        resp = client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                "Transcribe the spoken audio verbatim.",
            ],
        )
        return (resp.text or "").strip()


class GeminiTTSAdapter(TTSProvider):
    name = "gemini-3.8-flash-tts"

    def __init__(self, api_key: str | None = None, model: str = "gemini-3.8-flash-tts") -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.model = model

    async def synthesize(self, text: str, voice: str = "Kore") -> bytes:
        if not self.api_key:
            return b"RIFF" + text.encode("utf-8")[:64]
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        resp = client.models.generate_content(
            model=self.model,
            contents=text,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                    )
                ),
            ),
        )
        for cand in resp.candidates or []:
            for part in cand.content.parts or []:
                if getattr(part, "inline_data", None) and part.inline_data.data:
                    return bytes(part.inline_data.data)
        return b""


class DeepgramSTTAdapter(STTProvider):
    name = "deepgram-nova-2"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("DEEPGRAM_API_KEY", "")

    async def transcribe(self, audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
        if not self.api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not configured")
        raise NotImplementedError("Deepgram live adapter requires DEEPGRAM_API_KEY")


class ElevenLabsTTSAdapter(TTSProvider):
    name = "elevenlabs-turbo-v2.5"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY", "")

    async def synthesize(self, text: str, voice: str = "Rachel") -> bytes:
        if not self.api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is not configured")
        raise NotImplementedError("ElevenLabs live adapter requires ELEVENLABS_API_KEY")
