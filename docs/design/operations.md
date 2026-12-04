# 7–10. Logging, Errors, Security, and Skills

Sections 7 to 10 of the [system design](../DESIGN.md).

## 7. Logging and Observability

### Default Logging

Allowed:

- State transitions
- Component timings
- Model names
- Error categories
- Audio duration
- Transcript character count
- Response character count

Disabled by default:

- Raw audio
- Full transcripts
- Full prompts
- Full LLM responses
- Email or calendar payloads
- Secrets
- Authentication headers

### Example

```json
{
  "event": "turn_completed",
  "stt_ms": 820,
  "llm_ms": 2410,
  "tts_ms": 530,
  "input_chars": 18,
  "output_chars": 42
}
```

---

## 8. Error Handling

### Recoverable Failures

- Wake-word engine restart
- Microphone timeout
- Empty transcript
- STT timeout
- LLM timeout
- VOICEVOX unavailable
- Playback error

### Policy

1. Log a sanitized error.
2. Play a short local fallback sound or message when possible.
3. Release audio resources.
4. Return to `IDLE`.

The assistant must not remain stuck in `LISTENING` or `SPEAKING`.

---

## 9. Security and Privacy Model

### Trust Boundary

The local machine is the primary trusted environment.

External systems are untrusted unless explicitly configured.

### Rules

- Bind local service endpoints to loopback where possible.
- Do not expose Ollama or VOICEVOX directly to the LAN by default.
- Use OS keychain or protected local files for credentials.
- Never log authorization headers.
- Treat transcripts and memory as personal data.
- Require explicit user intent before persisting audio.
- Keep skill permissions separate.

---

## 10. Future Skill Model

A future skill should declare:

```text
name
description
permissions
input_schema
output_schema
confirmation_policy
timeout
```

Example permission classes:

- `local.read`
- `local.write`
- `network.read`
- `network.write`
- `account.read`
- `account.write`
- `device.control`
- `financial.read`
- `financial.write`

Write and high-impact operations should require explicit confirmation.

