import os
import pytest
from dotenv import load_dotenv

from services.gateway.providers.gemini import GeminiProvider

load_dotenv(".env")


@pytest.mark.asyncio
async def test_gemini_live_completion_and_embedding():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        pytest.skip("GEMINI_API_KEY not set")
    provider = GeminiProvider(api_key=api_key)
    resp = await provider.complete(
        model="gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": "Reply with exactly the single word: PONG"}],
        temperature=0.0,
        max_tokens=32,
    )
    assert "PONG" in resp.text.upper()
    assert resp.prompt_tokens > 0

    emb = await provider.embed(model="gemini-embedding-001", text="hello world")
    assert len(emb) >= 128
