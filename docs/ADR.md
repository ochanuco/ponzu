# Architecture Decision Records

Each decision lives in a topic file under [`adr/`](adr/). ADR numbers are stable, so a reference such as "ADR-013" resolves through this table.

| ADR | Topic |
| --- | --- |
| [ADR-001: Project Name](adr/project.md#adr-001-project-name) | Project and Platform |
| [ADR-002: Local-First Architecture](adr/project.md#adr-002-local-first-architecture) | Project and Platform |
| [ADR-003: Discord Is Excluded from the MVP](adr/project.md#adr-003-discord-is-excluded-from-the-mvp) | Project and Platform |
| [ADR-004: VOICEVOX as the Initial TTS Engine](adr/pipeline.md#adr-004-voicevox-as-the-initial-tts-engine) | Voice Pipeline |
| [ADR-005: Local LLM via Ollama-Compatible Interface](adr/pipeline.md#adr-005-local-llm-via-ollama-compatible-interface) | Voice Pipeline |
| [ADR-006: Public Repository with Local Private Data](adr/project.md#adr-006-public-repository-with-local-private-data) | Project and Platform |
| [ADR-007: Modular Pipeline and Adapter Boundaries](adr/pipeline.md#adr-007-modular-pipeline-and-adapter-boundaries) | Voice Pipeline |
| [ADR-008: Conversation State Machine](adr/pipeline.md#adr-008-conversation-state-machine) | Voice Pipeline |
| [ADR-009: Python with `uv`, Targeting Apple Silicon](adr/project.md#adr-009-python-with-uv-targeting-apple-silicon) | Project and Platform |
| [ADR-010: Substitute Wake Word Engine for the Initial Implementation](adr/pipeline.md#adr-010-substitute-wake-word-engine-for-the-initial-implementation) | Voice Pipeline |
| [ADR-011: Three-Command MVP Surface](adr/surfaces.md#adr-011-three-command-mvp-surface) | User Surfaces |
| [ADR-012: `qwen3:30b` as the Default Local LLM](adr/llm-latency.md#adr-012-qwen330b-as-the-default-local-llm) | Local LLM and Latency |
| [ADR-013: Acoustic Wake Word via a Whisper Gate](adr/pipeline.md#adr-013-acoustic-wake-word-via-a-whisper-gate) | Voice Pipeline |
| [ADR-014: Streaming Response with Sentence-Level Synthesis](adr/llm-latency.md#adr-014-streaming-response-with-sentence-level-synthesis) | Local LLM and Latency |
| [ADR-015: Follow-Up Window and Visible Reasoning](adr/llm-latency.md#adr-015-follow-up-window-and-visible-reasoning) | Local LLM and Latency |
| [ADR-016: `qwen3:30b-instruct` — Switching Models Instead of Switching Modes](adr/llm-latency.md#adr-016-qwen330b-instruct--switching-models-instead-of-switching-modes) | Local LLM and Latency |
| [ADR-017: Persona Memory Is Not Agent Memory](adr/memory.md#adr-017-persona-memory-is-not-agent-memory) | Persona Memory |
| [ADR-018: A Read-Only Web View, on the Standard Library](adr/surfaces.md#adr-018-a-read-only-web-view-on-the-standard-library) | User Surfaces |
