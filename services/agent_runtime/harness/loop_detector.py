from __future__ import annotations

from collections import deque
from typing import Any


class LoopDetector:
    """Detects exact-repeat and 2n alternating-cycle tool/response loops in O(1) memory."""

    def __init__(self, max_exact_repeats: int = 3, max_cycle_length: int = 3, maxlen: int = 20) -> None:
        self._max_exact = max_exact_repeats
        self._max_cycle = max_cycle_length
        self._history: deque[str] = deque(maxlen=maxlen)

    def record_tool_call(self, tool_name: str, args: dict[str, Any]) -> None:
        parts = [f"{k}={args[k]}" for k in sorted(args.keys())]
        self._history.append(f"tool_call|{tool_name}|{'|'.join(parts)}")

    def record_response(self, text: str) -> None:
        self._history.append(f"response|{text.strip()}")

    def clear(self) -> None:
        self._history.clear()

    def check_for_loop(self) -> str | None:
        n = len(self._history)
        if n < 2:
            return None
        hist = list(self._history)

        if n >= self._max_exact:
            tail = hist[-self._max_exact :]
            if len(set(tail)) == 1:
                return f"Same action repeated {self._max_exact} times: {tail[0]}"

        if n >= 4:
            for cycle_len in range(2, min(self._max_cycle, n // 2) + 1):
                window = hist[-(2 * cycle_len) :]
                if window[:cycle_len] == window[cycle_len:]:
                    return f"Detected repeating cycle of length {cycle_len}"

        return None
