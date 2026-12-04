<!-- textlint-disable ja-technical-writing/ja-no-mixed-period -->
<!-- English document: the Japanese-only period rule misreads quoted Japanese words. -->

# 5. Configuration and 6. Repository Layout

Sections 5 and 6 of the [system design](../DESIGN.md).

## 5. Configuration

## 5.1 Public Example Configuration

```yaml
wake_word:
  provider: "whisper"
  phrase: "ぽんず"
  sensitivity: 0.3 # a floor, not a probability -- see ADR-013
  model: "base"

stt:
  provider: "faster_whisper"
  model: "small"

llm:
  provider: "ollama"
  endpoint: "http://127.0.0.1:11434"
  model: "qwen3:30b-instruct"

tts:
  provider: "voicevox"
  endpoint: "http://127.0.0.1:50021"
  speaker_id: 14 # 冥鳴ひまり / ノーマル

privacy:
  persist_audio: false
  persist_transcripts: false
  persist_conversations: false
```

The committed repository should contain only an example configuration.

## 5.2 Runtime Configuration Location

```text
~/Library/Application Support/Ponzu/config.yaml
```

Potential future storage:

```text
~/Library/Application Support/Ponzu/
├── config.yaml
├── secrets.env
├── persona/          # OKF bundle: who ぽんず is (ADR-017, survives model swaps)
├── memory/           # OKF bundle: what ぽんず looked up (ADR-017, rebuildable)
├── ponzu.db
├── logs/
├── cache/
├── audio/
└── models/
```

`persona/` and `memory/` are separate on purpose: ADR-017 records that they
have opposite lifetimes, and that a model swap invalidates one and must not
touch the other.

`persona/` holds **layer 3 only**. What the repository tracks is layer 1's code
and layer 2's *shipped default*; layer 2's user override lives in `config.yaml`
here, alongside these bundles, and is runtime configuration like the rest of
this directory. The bundles differ from it in one way that matters: ぽんず
writes them, and a user may delete them outright.

Neither is a git repository. Their history lives inside the bundle — lineage
links for what a belief came from, an optional `log.md` for when it changed —
because ROADMAP Phase 4 requires deletion to actually delete, and git history
would keep what was deleted. Surviving a rebuild is a backup concern.

---

## 6. Repository Layout

```text
ponzu/
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example
├── config/
│   └── default.example.yaml
├── docs/                  # ADR, DESIGN, ROADMAP, SECURITY and their topic files
├── src/
│   └── ponzu/
│       ├── cli.py
│       ├── core/          # config, paths, logging, state machine, orchestrator
│       ├── adapters/      # protocol definitions + registry
│       ├── audio/
│       ├── wakeword/
│       ├── stt/
│       ├── llm/
│       ├── tts/
│       └── web/
└── tests/
```

The implementation language is **Python managed by `uv`** (see ADR-009). Design
documents live under `docs/`; only `README.md` remains at the repository root.
The `src/ponzu/` package layout keeps the installable module namespace explicit
and matches `uv`'s default src-layout support.

