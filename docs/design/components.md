<!-- textlint-disable ja-technical-writing/ja-no-mixed-period -->
<!-- English document: the Japanese-only period rule misreads quoted Japanese words. -->

# 4. Component Design

Section 4 of the [system design](../DESIGN.md).

## 4.1 Orchestrator

The orchestrator owns the conversation state machine and invokes adapters.

### Responsibilities

- State transitions
- Timeouts
- Cancellation
- Error recovery
- Context assembly
- Adapter invocation
- Metrics and structured logs

### State Model

```text
IDLE
LISTENING
TRANSCRIBING
THINKING
SPEAKING
ERROR
```

All recoverable failures should transition through `ERROR` and return to `IDLE`.

---

## 4.2 Wake Word Detector

### Interface

```text
start()
stop()
on_detected(callback)
is_running -> bool
```

`is_running` was added by ADR-010: without it the orchestrator cannot tell an
idle detector from one that has died, and the loop waits forever on an engine
that will never fire again.

### Requirements

- Detect "ぽんず"
- Operate continuously with low CPU use
- Expose confidence where available
- Support configurable sensitivity
- Avoid persisting microphone audio

### Implementation

ADR-013: an energy gate in front of the existing `faster-whisper` recogniser,
rather than a dedicated wake-word engine. Transcription runs only once the RMS
threshold has been crossed, so silence is nearly free. `sensitivity` is the
minimum transcript confidence accepted for a match.

The detector holds the microphone while idling and releases it before invoking
the callback, because `voice_turn` opens its own capture stream.

### Future Considerations

- Custom wake-word model
- Prefix phrase such as "ねえ、ぽんず"
- Per-room calibration
- False-positive evaluation corpus

---

## 4.3 Audio Input and Utterance Capture

### Responsibilities

- Open microphone stream
- Buffer audio after wake detection
- Detect end of speech
- Apply maximum utterance timeout
- Give up early when speech never starts
- Normalize audio format for STT

`silence_timeout_ms` only applies once speech has been detected, so an
utterance that never begins would otherwise run the full `max_utterance_ms`.
Ten seconds of nothing reads as a broken assistant, so `speech_start_timeout_ms`
bounds the wait for speech to begin.

```text
capture_utterance(max_duration_ms, silence_timeout_ms,
                  speech_start_timeout_ms=None) -> AudioBuffer
```

`speech_start_timeout_ms` is an optional per-call override of the configured
default, falling back to it when omitted. ADR-015's follow-up window needs a
different budget for "wait for speech to begin" than an ordinary turn does —
that is the same question with a different answer, not a different mechanism,
so it is a parameter rather than a second method.

### Recommended Runtime Format

- Mono PCM
- 16 kHz or adapter-native sample rate
- 16-bit signed samples

The exact format may vary internally, but adapter boundaries should be explicit.

---

## 4.4 Speech-to-Text Adapter

### Candidate Backends

- `whisper.cpp`
- `faster-whisper`
- Apple-native alternatives if appropriate

### Interface

```text
transcribe(audio) -> Transcript
```

### Transcript Model

```text
text
language
confidence
duration_ms
```

Confidence may be unavailable depending on the backend.

### Vocabulary Biasing

`stt.initial_prompt` seeds the recogniser with words it would otherwise not
reach for. Proper nouns are where an open-vocabulary model fails hardest:
"うば茶" came back as "うばちゃん" and "奪茶", and the assistant then confidently
"corrected" the user's spelling.

Measured on the `small` model:

| | Without | With |
| --- | --- | --- |
| うば茶 | うばちゃ | うば茶 |
| うば茶に書いて | うばちゃんに書いて | うば茶に書いて |

It does **not** help the wake gate. A two-mora phrase in isolation gives the
model no context for the bias to act on — `ぽんず` still comes back as `コンズ`
with the prompt set, so ADR-013's edit-distance match stays necessary.

---

## 4.5 Local LLM Adapter

### Initial Backend

Ollama-compatible local HTTP API.

### Interface

```text
generate(messages, options) -> ModelResponse
```

### Responsibilities

- Transport only
- Model selection
- Timeout handling
- Streaming support later

### Non-Responsibilities

- Persona definition
- Tool execution
- Memory policy
- Prompt construction

These remain in the orchestration and application layers.

---

## 4.6 Prompt and Persona Layer

Ponzu's identity must remain independent of its voice provider.

### Initial Persona Direction

- Concise
- Calm
- Familiar but not overly casual
- Technically capable
- Minimal unnecessary chatter
- Occasional light humor
- No claim of actions not actually performed
- Asks rather than guesses when the input looks garbled

Speech recognition errors are unavoidable, so the assistant receives malformed
input as a matter of course. Asserting a confident interpretation of a garbled
proper noun is the failure mode observed in practice — told "うば茶" and given
"こっちゃんのうばっちゃん", it replied that this was a typo and stated the
"correct" spelling, which it had no basis for.

### Persona Memory

ADR-017 splits what ぽんず *is* from what it can look up. The persona side has
three layers, by who writes them:

```text
1. identity     code    immutable  the name, and the honesty constraints
2. character    config  human      tone, speech habits, response limits
3. relationship store   ぽんず      accumulated, with lineage
```

Layer 3 is an OKF graph that records how a trait was arrived at, and the system
prompt is a **projection** compiled from it under a hard character cap. The cap
belongs to the projection, not the store: the store may grow because it is
never loaded whole. At the cap the compile step drops layer 3 traits, least
recently reinforced first; layers 1 and 2 are never dropped, because layer 1
carries the honesty constraints.

Only layers 1 and 2 exist today, and both are currently one `DEFAULT_PERSONA`
constant in code. ADR-017 puts layer 2 in configuration; extracting it has not
been done yet.

### Prompt Inputs

- System persona (the projection above)
- Current user utterance
- Limited session history
- Optional skill results
- Response constraints

Prompts containing private user data must never be committed to the public repository.

---

## 4.7 TTS Adapter

### Initial Backend

VOICEVOX Engine.

### Interface

```text
synthesize(text, voice_config) -> Audio
```

### Configuration

- Engine endpoint
- Speaker ID
- Speed
- Pitch
- Intonation
- Volume

All voice settings should be user configuration, not hard-coded.

---

## 4.8 Audio Output

### Responsibilities

- Play synthesized audio
- Report completion
- Support cancellation
- Prevent overlapping assistant speech
- Play a sequence of clips back to back without a gap between them

Sentence-level synthesis (ADR-014) hands playback one clip at a time while the
model is still generating, so clips must queue rather than overlap or race.

### Future Capability

Barge-in should stop playback and transition to listening.

