# Ponzu Documentation

Ponzu is a local-first voice assistant designed to run primarily on Apple Silicon.

This archive contains the current project decisions and initial design documents.

## Files

- `ADR.md` — Architecture Decision Records (index; decisions in `adr/`)
- `ROADMAP.md` — Development roadmap
- `DESIGN.md` — Initial system design (index; sections 4–10 in `design/`)
- `SECURITY.md` — Public repository and secrets handling policy

## Current MVP Scope

1. Wake word detection — currently an Enter-key substitute behind the real
   interface, not acoustic detection (ADR-010)
2. Speech-to-text
3. Local LLM inference
4. Text-to-speech via VOICEVOX
5. Audio playback
6. Return to idle state

Discord and external cloud APIs are intentionally excluded from the MVP.
