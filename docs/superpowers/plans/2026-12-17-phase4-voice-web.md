# Phase 4: Real-Time Voice Plane & Next.js Ops Console

## Part A: Real-Time Voice AI (`services/voice`)
- `services/voice/vad.py`: Energy/Silero-compatible VAD + Semantic Turn/Backchannel detector (`uh-huh`, `mm-hmm`, `yeah` vs real interruption).
- `services/voice/providers.py`: Pluggable STT/TTS adapters defaulting to Gemini (`gemini-3.5-transcribe`, `gemini-3.8-flash-tts`) with Deepgram & ElevenLabs adapters.
- `services/voice/flows.yaml` & `services/voice/pipeline.py`: Declarative YAML voice flow engine, `<100ms` barge-in queue flush, and warm HITL handoff brief generator.
- `services/voice/app.py` & `services/voice/main.py`: FastAPI + `/ws/voice` WebSocket streaming endpoint.
- Tests: `tests/unit/test_voice_pipeline.py`, `tests/integration/test_voice_e2e.py`.

## Part B: Next.js TypeScript Ops Console (`apps/web`)
- Real JWT login/register (`POST /v1/auth/login`, `POST /v1/auth/register`) against Gateway (`http://localhost:8000`).
- Streaming Agent Chat & Voice WS Tester, HITL Approval Queue (Agent + OCR), OTel Trace Replay Explorer, SQL Workbench (`sqlglot` RLS), RAG Citation Viewer, and Grafana/Prometheus links.
- Verified with `npm install`, `npx tsc --noEmit`, and `npm run build`.
