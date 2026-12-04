<!-- textlint-disable ja-technical-writing/ja-no-mixed-period -->
<!-- English document: the Japanese-only period rule misreads quoted Japanese words. -->

# Voice Pipeline

Adapters, the state machine, TTS, and wake-word detection. See [ADR.md](../ADR.md) for the index.

---

## ADR-004: VOICEVOX as the Initial TTS Engine

- **Status:** Accepted
- **Decision:** The MVP will use VOICEVOX for speech synthesis.

### Context

A.I.VOICE and 結月ゆかり remain desirable future options, but their Windows dependency complicates an Apple Silicon-first MVP.

### Consequences

- VOICEVOX Engine is the initial TTS backend.
- TTS must be behind an adapter interface.
- Voice identity and assistant identity are kept separate.
- Future engines may include A.I.VOICE, Style-Bert-VITS2, or other local engines.

---

## ADR-005: Local LLM via Ollama-Compatible Interface

- **Status:** Accepted
- **Decision:** The initial LLM integration will use a local Ollama-compatible HTTP interface.

### Context

The implementation should avoid coupling the application core to a single model.

### Consequences

- The LLM layer is accessed through an adapter.
- Model name and endpoint are configuration values.
- Prompt construction and conversation state remain outside the adapter.
- Other runtimes may be added later.

---

## ADR-007: Modular Pipeline and Adapter Boundaries

- **Status:** Accepted
- **Decision:** Wake word, STT, LLM, TTS, audio I/O, and future skills will be independently replaceable components.

### Proposed Core Interfaces

```text
WakeWordDetector
SpeechRecognizer
LanguageModel
SpeechSynthesizer
AudioInput
AudioOutput
Skill
MemoryStore   -- split in two by ADR-017: persona memory and agent memory
              -- have opposite lifetimes and cannot share one store
```

### Consequences

- MVP implementation can remain simple.
- Components can be benchmarked independently.
- Platform-specific engines do not leak into the application core.
- Future cloud and remote adapters remain possible without redesigning the whole system.

---

## ADR-008: Conversation State Machine

- **Status:** Accepted
- **Decision:** The MVP will use an explicit state machine rather than an implicit event chain.

### States

```text
IDLE
LISTENING
TRANSCRIBING
THINKING
SPEAKING
ERROR
```

### Primary Transition

```text
IDLE
 -> LISTENING
 -> TRANSCRIBING
 -> THINKING
 -> SPEAKING
 -> IDLE
```

### Text Transition

`ponzu chat` (ADR-011) takes typed input, so no audio is captured and nothing is
transcribed:

```text
IDLE
 -> THINKING
 -> SPEAKING   (only when speech output is requested)
 -> IDLE
```

`IDLE -> THINKING` and `THINKING -> IDLE` are therefore legal transitions.

The alternative — routing text turns through `LISTENING` and `TRANSCRIBING`
anyway — was rejected. Those states would be a lie in the log trace, and the
state trace is the primary evidence for diagnosing a stuck assistant.

### Recovery Transitions

- Any state may transition to `ERROR`.
- `ERROR` may only transition to `IDLE`.

### Consequences

- Cancellation and timeout behavior can be implemented consistently.
- UI or status indicators can be added later.
- Failures can return safely to `IDLE`.
- The transition table is explicit and closed: a transition not listed above is
  a programming error and raises, rather than silently corrupting the trace.

---

## ADR-010: Substitute Wake Word Engine for the Initial Implementation

- **Status:** Accepted
- **Decision:** The first implementation may ship a **substitute** wake-word
  trigger instead of true acoustic "ぽんず" detection, provided it sits behind
  the `WakeWordDetector` interface defined in ADR-007.

### Context

Acoustic wake-word detection for a Japanese phrase requires either a custom
trained model or a licensed engine. Blocking the entire voice loop on that work
would prevent the rest of the pipeline from being exercised end to end.

### Interface

```text
start()
stop()
on_detected(callback)
is_running -> bool
```

`is_running` is an addition to the three methods listed in DESIGN section 4.2.
Without it the orchestrator cannot distinguish "idle, waiting for a wake word"
from "the detector has died", and those two states look identical from the
outside: the loop simply never fires again.

This is not hypothetical. The keyboard substitute reaches end-of-stream when
stdin is not interactive — piped input, a service manager with no controlling
terminal — and its reader thread exits immediately. A loop that only watches
its own stop flag then spins forever without ever being able to accept a turn,
which DESIGN section 8 forbids ("the assistant must not remain stuck").

DESIGN section 8 also lists "wake-word engine restart" as a recoverable
failure, which likewise requires the loop to be able to observe that the engine
is no longer running.

### Consequences

- The interface (`start` / `stop` / `on_detected` / `is_running`) is fixed now;
  the engine behind it is not.
- `run_forever` exits when the detector stops on its own, instead of spinning.
- `ponzu start` refuses to start the keyboard substitute on a non-interactive
  stdin, rather than appearing to run while being unable to ever respond.
- **`stop()` must not return while the detector thread is still inside its
  audio backend.** Python runs `atexit` handlers while daemon threads are
  still executing, and `sounddevice` terminates PortAudio from one. A detector
  thread still tearing its stream down then deadlocks against that teardown on
  a CoreAudio HAL mutex, and the process hangs on exit with both threads in
  `__psynch_mutexwait`. Observed and captured with `sample(1)`:

  ```text
  main    Py_Exit -> atexit -> Pa_Terminate -> AudioOutputUnitStop
                  -> std::recursive_mutex::lock()   [blocked]
  gate    FinishStoppingStream -> AudioDeviceStop_mac_imp
                  -> HALB_Mutex::Lock()             [blocked]
  ```

  The join in `stop()` therefore has to be long enough to cover a slow
  CoreAudio close, not merely long enough for the loop to notice the stop
  flag.
- The MVP ships a keyboard-triggered detector as the default so `ponzu start`
  is runnable, and an always-on detector for testing.
- A real acoustic engine is a drop-in replacement selected by configuration —
  no orchestrator change may be required to adopt it.
- DESIGN section 4.2's requirement "Detect ぽんず" was **not** satisfied by the
  MVP. ADR-013 closes that gap; the keyboard detector remains available and is
  still what `ponzu chat`-style non-audio use relies on.

---

## ADR-013: Acoustic Wake Word via a Whisper Gate

- **Status:** Accepted
- **Decision:** Acoustic detection of "ぽんず" is implemented by reusing the
  existing `faster-whisper` STT behind an energy gate, rather than adding a
  dedicated wake-word engine. It becomes the default `wake_word.provider`.

### Context

ADR-010 accepted a keyboard substitute and left the real engine open. Three
dedicated options were evaluated against the constraint that the phrase is
Japanese and the machine is Apple Silicon:

| Option | Japanese | New dependency | Credential | Effort |
| --- | --- | --- | --- | --- |
| openWakeWord | pretrained models are English only | ONNX runtime | none | trains a custom model from synthetic speech |
| Porcupine | supported, inference is local | `pvporcupine` | free AccessKey | small |
| sherpa-onnx KWS | no practical Japanese model | `sherpa-onnx` | none | large |

Porcupine is the strongest on accuracy and CPU, but its AccessKey is exactly
what SECURITY.md classifies as a credential that must never be committed, and
it makes a core MVP function depend on a proprietary service registration.
openWakeWord and sherpa-onnx both require producing a Japanese model that does
not currently exist.

Meanwhile the project already ships a Japanese speech recogniser.

### Decision

The gate runs on its own thread:

```text
mic stream -> RMS above threshold? -> accumulate until silence
           -> transcribe the window with a small model
           -> phrase match -> fire the callback
```

Transcription only runs when the energy gate has already detected speech, so
silence costs almost nothing beyond reading the stream.

`wake_word.sensitivity` finally has a meaning: it is the minimum transcript
confidence accepted for a match. ADR-010 reserved the field for exactly this.

### Consequences

- No new dependency and no credential. The `stt` extra, already required for
  the voice loop, is the only thing needed.
- The gate uses its own `wake_word.model`, defaulting to `base`, kept separate
  from `stt.model` so the gate stays cheap while transcription stays accurate.
  The measurements below are why it is `base` and not `tiny`.
- Matching normalises the transcript (NFKC, drop punctuation, fold katakana to
  hiragana) and then accepts an **edit distance of 1** against the phrase, not
  an exact match. Measurements below show why exact matching does not work.
- The gate model is **`base`**, not `tiny`.
- Accuracy is worse than a purpose-built detector. Expect false negatives on a
  quiet or distant utterance and occasional false positives on similar-sounding
  speech. This is the accepted trade for shipping without a credential.
- CPU cost is proportional to how much speech is in the room, not to elapsed
  time — but a noisy room does mean continuous transcription.
- The detector owns the microphone while idling and must release it before the
  turn runs, since `voice_turn` opens its own capture stream.
- Porcupine remains a drop-in future provider if the false-positive rate proves
  unacceptable. ADR-010's interface is unchanged, so adopting it is a
  configuration change plus one new module.

### Measurements

Synthesised through VOICEVOX at 16 kHz and fed to the recogniser. **No model
size transcribes the isolated phrase correctly:**

| Model | "ぽんず" | "ねえぽんず" | warm latency |
| --- | --- | --- | --- |
| `tiny` | コンゼ | メイコンゼ | ~130 ms |
| `base` | コンズ | メイポンズ | ~280 ms |
| `small` | コンズ | メーコンズ | ~780 ms |

A two-mora word in isolation gives the model almost no context, and it lands on
コンズ/コンゼ every time. Listing observed spellings as variants would be
overfitting to one recogniser's quirks, so matching is by edit distance on the
normalised form instead — `こんず` is distance 1 from `ぽんず`.

Distance was chosen by measuring both directions against the transcriptions
above and 24 everyday phrases:

| Max distance | Detected | False positives |
| --- | --- | --- |
| 1 | 5/7 | 1/24 (`ポーズ`) |
| 2 | 7/7 | 11/24 (`こんにちは`, `こんばんは`, `そんな`, `ほんと`, …) |

Distance 2 is unusable. Distance 1 is the setting, and it is what forces the
gate model up to `base`: `tiny`'s コンゼ is distance 2 away and would never
fire.

`sensitivity` compares against `exp(mean(avg_logprob))`, which measured
~0.42 for every utterance tried — correct and incorrect alike. It is therefore
a floor against garbage, not a discriminating threshold, and the default is set
below the observed band rather than at the 0.6 the original DESIGN example
suggested. Do not read it as a probability.
