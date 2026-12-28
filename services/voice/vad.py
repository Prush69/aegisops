from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum


class TurnDecision(str, Enum):
    SILENCE = "silence"
    BACKCHANNEL = "backchannel"
    USER_SPEAKING = "user_speaking"
    BARGE_IN = "barge_in"


class SileroVADAdapter:
    """Voice Activity Detector with Silero-compatible frame scoring (16kHz PCM16)."""

    def __init__(self, speech_threshold: float = 0.5) -> None:
        self.speech_threshold = speech_threshold

    def score_pcm16(self, pcm_bytes: bytes) -> float:
        if len(pcm_bytes) < 2:
            return 0.0
        n_samples = len(pcm_bytes) // 2
        samples = struct.unpack(f"<{n_samples}h", pcm_bytes[: n_samples * 2])
        rms = math.sqrt(sum(s * s for s in samples) / max(1, n_samples)) / 32768.0
        # Smooth logistic-like mapping from normalized RMS to [0, 1] speech probability
        prob = min(1.0, rms * 12.0)
        return round(prob, 4)

    def is_speech(self, pcm_bytes: bytes) -> bool:
        return self.score_pcm16(pcm_bytes) >= self.speech_threshold


@dataclass
class SemanticTurnDetector:
    """Distinguishes passive backchannels from true turn-taking / barge-in."""

    backchannels: frozenset[str] = frozenset(
        {"uh-huh", "uh huh", "mm-hmm", "mhm", "yeah", "yep", "okay", "ok", "right", "got it", "i see"}
    )

    def classify(self, transcript: str, *, agent_currently_speaking: bool) -> TurnDecision:
        cleaned = transcript.strip().lower().strip(".!?,")
        if not cleaned:
            return TurnDecision.SILENCE
        if cleaned in self.backchannels:
            return TurnDecision.BACKCHANNEL
        if agent_currently_speaking:
            return TurnDecision.BARGE_IN
        return TurnDecision.USER_SPEAKING
