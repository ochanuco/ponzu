# Ponzu Initial System Design

## 1. Purpose

Ponzu is a local-first voice assistant intended to operate as a familiar household companion.

The first implementation targets a MacBook Pro M1 Max with 64 GB of memory and uses local speech recognition, local LLM inference, and VOICEVOX speech synthesis.

---

## 2. MVP Requirements

### Functional Requirements

1. Wait in an idle state.
2. Detect the wake word "ぽんず".
3. Capture the user's next utterance.
4. Convert speech to text.
5. Send the text and minimal conversation context to a local LLM.
6. Convert the generated response to speech.
7. Play the response.
8. Return to idle.
9. Recover from component errors without requiring restart.

### Non-Functional Requirements

- Local processing by default
- No paid cloud API required
- Replaceable STT, LLM, and TTS engines
- No personal-data persistence by default
- Clear operational logs without raw user content
- Apple Silicon support
- Low enough latency for conversational use

---

## 3. High-Level Architecture

```text
+------------------+
| Microphone Input |
+--------+---------+
         |
         v
+------------------+
| Wake Word Engine |
+--------+---------+
         |
         v
+------------------+
| Utterance Capture|
| + VAD / Timeout  |
+--------+---------+
         |
         v
+------------------+
| STT Adapter      |
+--------+---------+
         |
         v
+------------------+
| Orchestrator     |
| - State machine  |
| - Prompt builder |
| - Short context  |
+--------+---------+
         |
         v
+------------------+
| Local LLM Adapter|
| Ollama-compatible|
+--------+---------+
         |
         v
+------------------+
| TTS Adapter      |
| VOICEVOX         |
+--------+---------+
         |
         v
+------------------+
| Audio Output     |
+------------------+
```

---

## Sections

Sections 4 to 10 live in topic files. Section numbers are stable, so a
reference such as "DESIGN section 4.5" resolves through this table.

| Section | File |
| --- | --- |
| 4. Component Design (4.1 Orchestrator to 4.8 Audio Output) | [design/components.md](design/components.md) |
| 5. Configuration, 6. Repository Layout | [design/configuration.md](design/configuration.md) |
| 7. Logging and Observability, 8. Error Handling, 9. Security and Privacy Model, 10. Future Skill Model | [design/operations.md](design/operations.md) |

---

## 11. Open Decisions

### Resolved

| Decision | Outcome | Reference |
| --- | --- | --- |
| Primary implementation language | Python + `uv` | ADR-009 |
| Target platform | macOS on Apple Silicon | ADR-009 |
| Menu bar UI versus CLI-only MVP | CLI-only for the MVP | ADR-011 |
| Wake-word engine | Substitute engine initially, behind a stable interface | ADR-010 |
| STT backend | `faster-whisper`, default model size `small` | ADR-009 |
| Default local LLM | `qwen3:30b-instruct` — 0.23 s to first character | ADR-016 |
| VOICEVOX speaker | 冥鳴ひまり / ノーマル (style id 14) | section 5.1 |
| License | MIT | `LICENSE` |

### Still Open

- Packaging and process supervision
- Short-term context retention policy

### Measured Latency

End to end on an M1 Max / 64 GB over three consecutive `ponzu start` turns,
warm model, `qwen3:30b` + `faster-whisper` `small` + VOICEVOX:

| Turn | Utterance | STT | LLM | TTS | Stop speaking → reply starts |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.6 s | 1531 ms | 4833 ms | 1384 ms | 6.4 s |
| 2 | 4.2 s | 874 ms | 4064 ms | 1030 ms | 4.9 s |
| 3 | 6.2 s | 1016 ms | 4114 ms | 1096 ms | 5.1 s |

Cold-loading the 18 GB model costs ~27 s once, before the first turn. Through the
real pipeline the persona's response-length constraint (section 4.6) keeps
reasoning short; ADR-012, ADR-014, and ADR-016 record the decisions this
evidence led to.

---

## 12. MVP Command Surface

The first milestone delivers exactly three commands (ADR-011).

| Command | Purpose |
| --- | --- |
| `ponzu doctor` | Verify configuration and probe every dependency, reporting per-component status without starting the loop. |
| `ponzu chat` | Text-in/text-out conversation against the LLM adapter. Exercises orchestration without audio hardware. |
| `ponzu start` | The full voice loop described in section 3. |

`ponzu chat` exists so the orchestration, prompt, and LLM layers can be
developed and tested on machines without a microphone, VOICEVOX, or an STT
model present.
