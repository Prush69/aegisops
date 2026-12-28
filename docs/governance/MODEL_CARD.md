# AegisOps Model Card & Routing Policy

- **Fast Tier (`gemini-3.5-flash-lite`):** Low-complexity triage, summarization, semantic-cache miss fill.
- **Balanced Multimodal Tier (`gemini-3.8-flash`):** Vision OCR with normalized bounding boxes, RAG synthesis, structured JSON.
- **Frontier Reasoning Tier (`gemini-4-argon`):** Multi-hop agent planning, SQL generation, verification critic.
- **Self-Hosted Open-Weight Tier (`vllm-qwen2.5-7b-instruct`):** Optional on-prem/air-gapped serving via `VLLMProviderAdapter`.
- **Voice Tier (`gemini-3.5-transcribe`, `gemini-3.8-flash-tts`):** Streaming STT/TTS with `<100ms` barge-in flush.
