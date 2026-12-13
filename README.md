# TutorCopilot — Eval-Driven Hybrid RAG & Production Agent

An **eval-first** hybrid RAG and ReAct **AI tutor agent** built for AI engineering portfolios and production workflows. Every layer — retrieval, agent tooling, guardrails, memory, streaming UI, LoRA export, and regression gating — is tested hermetically (no API key or model download required for tests or CI).

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-123%20hermetic-16a34a.svg)](#running-tests)
[![Ruff](https://img.shields.io/badge/lint-ruff-4f46e5.svg)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

---

## Highlights

- **Phase 1 — Eval-Driven Hybrid RAG:** BM25 + dense vector search fused with Reciprocal Rank Fusion (RRF), optional cross-encoder reranking, inline `[n]` citations, LLM-as-judge faithfulness/relevance scoring, and full JSON execution traces.
- **Phase 2 — Hardened ReAct Agent & Study UI:**
  - **Unified async Plan → Act → Observe loop** with deterministic grounding (mandatory search before domain answers, code execution for code requests), cycle detection, and structured multi-turn message history.
  - **Hardened tool suite:** `search_knowledge` (with per-request rerank override), sandboxed `run_python` (AST blocklist, `python -I`, temp cwd, stripped env, async timeout), SSRF-protected `fetch_url` (private/loopback/redirect guards), live-indexed `save_note`, and index-grounded `quiz_me`.
  - **Per-conversation memory & real topic tracking:** Isolated session windows with episodic disk persistence/resume (`GET /agent/conversations`), canonical AI-engineering topic extraction, and confusion/failure-aware weakness scoring.
  - **Production guardrails & observability:** Per-client token-bucket rate limiting (`429`), input sanitization (`400`), path-traversal validation, OpenTelemetry span instrumentation, and per-request trace files.
  - **Interactive Web UI (`/`):** Live SSE step streaming, XSS-safe Markdown + code blocks with Copy buttons, clickable `[n]` citation source previews, Saved Chats sidebar, ranked Weak Topics + quick Quiz button, slide-over Trace Inspector drawer, and voice STT/TTS (browser speech + Groq Whisper + `edge-tts`).
- **Phase 3 — LoRA MLOps & Eval-Gated CI/CD:** Episodic trace → LoRA SFT export (`app/finetune/`), hermetic `--check-only` validation, LoRA training & vLLM serving scripts (`scripts/finetune_lora.py`, `scripts/vllm_serve.py`), regression gate (`make gate`), drift monitoring (`make drift-check`), and GitHub Actions CI ([.github/workflows/eval.yml](.github/workflows/eval.yml)).

---

## Why This Project?

Every AI engineering interview asks:
- *"How do you measure RAG quality?"* → **Golden dataset + MRR / hit@k + LLM-as-judge faithfulness & relevance**
- *"How do you debug a bad answer?"* → **Full per-request traces + live Trace Inspector UI**
- *"How do you make an agent safe in production?"* → **Sandboxed Python execution, SSRF guards, rate limits, path validation, deterministic grounding, and cycle detection**
- *"How do you prevent regressions?"* → **Eval-gated CI (`make gate`) + direction-aware drift monitoring (`make drift-check`)**
- *"How do you turn real usage into a fine-tune?"* → **Synthetic-data-isolated episodic logs → LoRA JSONL export → `trl`/`peft` + vLLM serve**

---

## Quickstart

### 1. Prerequisites
- Python 3.11+
- Git
- *(Optional)* OpenAI-compatible API key (OpenAI, Groq, Ollama, vLLM, etc.) for generation, agent chat, and judge evals

### 2. Setup
```bash
git clone https://github.com/ebrahim-rabie/tutorcopilot.git
cd tutorcopilot
python -m venv .venv
.venv/Scripts/activate    # Windows
# source .venv/bin/activate  # Linux/macOS
pip install -e ".[dev]"
cp .env.example .env
# Edit .env and add TC_LLM_API_KEY if you want live generation/agent chat
```

### 3. Build the Index
```bash
make index
# or: python scripts/index_docs.py
```
Downloads `all-MiniLM-L6-v2` (~80 MB) on first run and indexes the knowledge docs in `data/sources/` (plus any personal notes in `data/notes/`).

### 4. Run Evaluations & Eval Gate
```bash
make eval         # Retrieval (+ generation if TC_LLM_API_KEY is set)
make gate         # Phase 3 CI gate: retrieval + agent e2e + conversation + finetune replay
make drift-check  # Trend check vs pinned evals/drift_baseline.json
```

Verified retrieval baseline (markdown chunking + hybrid RRF, `--no-rerank`):
```text
n=18  MRR=0.889  hit@1=0.778  hit@3=1.000  hit@5=1.000
tool_faithfulness=1.0  pass_rate=1.0  drift=PASS (warn=0 fail=0)
```

### 5. Start the App
```bash
make serve
# or: uvicorn app.main:app --reload --port 8000
```
Open **http://localhost:8000** for the interactive Web UI (or **http://localhost:8000/docs** for Swagger/OpenAPI).
- Stream agent thoughts and tool calls live over SSE, with rendered Markdown, code copy buttons, and clickable `[1]` citation previews.
- Click any `trace <id>` link to inspect the execution timeline in the slide-over **Trace Inspector**.
- Click any item under **Saved chats** to load and resume a past session, or hit **Quiz me** to drill weak topics.
- Use the **mic** button for dictation (browser SpeechRecognition or Groq Whisper via `POST /agent/transcribe`) and the **speaker** toggle for read-aloud (browser speech or `edge-tts` via `POST /agent/speak`).

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Interactive chat Web UI (SPA) |
| `GET` | `/health` | Index chunk count, LLM/STT status, TTS provider |
| `POST` | `/ask` | Phase 1 grounded RAG Q&A with citations & trace ID |
| `POST` | `/agent/ask` | Phase 2 ReAct agent loop (JSON response) |
| `POST` | `/agent/stream` | Phase 2 ReAct agent loop (Server-Sent Events) |
| `GET` | `/agent/conversations` | List saved episodic conversations |
| `GET` | `/agent/conversations/{id}` | Load a saved conversation by ID |
| `DELETE` | `/agent/conversations/{id}` | Persist and close a conversation session |
| `GET` | `/agent/memory/weak-topics` | Weakest topic + ranked domain mastery list |
| `POST` | `/agent/transcribe` | Speech-to-text via configured Whisper model |
| `POST` | `/agent/speak` | Text-to-speech (`audio/mpeg`) via `edge-tts` |
| `GET` | `/traces/{trace_id}` | Full JSON execution trace for a request |

Example RAG request:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RRF and what k value is typical?"}'
```

---

## Project Structure

```text
tutorcopilot/
├── app/                         # Core application package
│   ├── agent/                   # Unified async ReAct loop + FastAPI routes
│   ├── finetune/                # Phase 3: LoRA schema, export pipeline, --check-only
│   ├── guardrails/              # Token-bucket rate limiter, input validation, faithfulness
│   ├── memory/                  # Per-conversation sessions, domain topic tracking, episodic store
│   ├── observability/           # Optional OpenTelemetry span instrumentation
│   ├── static/                  # Zero-dependency Web UI (HTML/CSS/JS) served at /
│   ├── streaming/               # SSE event formatting and streaming adapter
│   ├── tools/                   # Sandboxed tools: search, python, fetch_url, save_note, quiz_me
│   ├── chunking.py              # Recursive / Markdown / Semantic chunkers
│   ├── drift.py                 # Direction-aware metric drift detection
│   ├── embedding.py             # Local (SentenceTransformers) / API embedders
│   ├── eval_conversation.py     # Multi-turn conversation eval harness
│   ├── eval_finetune.py         # Export metrics + tool_faithfulness replay
│   ├── eval_gate.py             # Regression diff + absolute floor gate logic
│   ├── eval_harness.py          # Retrieval + generation eval harness
│   ├── fake_llm.py              # Shared scripted fake LLM client (hermetic)
│   ├── generate.py              # Generator (LLM) + Judge (LLM-as-judge)
│   ├── index.py                 # Hybrid search (BM25 + dense + RRF), incremental indexing
│   ├── main.py                  # FastAPI app factory, guardrails, traces, SPA mount
│   ├── pipeline.py              # Phase 1 answer_question() orchestration
│   ├── rerank.py                # CrossEncoderReranker
│   ├── serving.py               # OpenAI-compatible vLLM readiness probe
│   ├── settings.py              # Pydantic Settings (TC_* env vars)
│   └── tracing.py               # Trace recorder + safe ID validation
├── config/                      # Generated index + LoRA train/val exports
├── data/
│   ├── episodic/                # Saved real conversations (LoRA export input)
│   ├── memory/                  # Persistent topic mastery (topics.json)
│   ├── notes/                   # User notes saved by save_note (live-indexed)
│   └── sources/                 # 6 AI-engineering knowledge docs
├── docs/                        # DESIGN.md, EVALS.md, FINETUNE.md, PHASE3.md
├── evals/                       # Golden queries, conversation tests, pinned baselines
├── scripts/                     # index_docs, run_evals, e2e checks, LoRA/vLLM, drift_check
├── tests/                       # 123 hermetic pytest tests (no network / no downloads)
├── .github/workflows/eval.yml   # CI: ruff + pytest + index + eval gate + drift check
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `TC_LLM_API_KEY` | *empty* | OpenAI-compatible API key. Empty = retrieval-only mode. |
| `TC_LLM_BASE_URL` | `https://api.openai.com/v1` | Override for Groq, Ollama, vLLM, etc. |
| `TC_LLM_MODEL` | `gpt-4o-mini` | Generation & agent model. |
| `TC_LLM_JUDGE_MODEL` | *same as model* | Optional dedicated judge model. |
| `TC_MAX_TOKENS` | `4000` | Max completion tokens per call. |
| `TC_EMBEDDING_MODE` | `local` | `local` (sentence-transformers) or `api`. |
| `TC_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model name. |
| `TC_USE_RERANK` | `true` | Enable cross-encoder reranking. |
| `TC_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker model. |
| `TC_CHUNK_STRATEGY` | `markdown` | `markdown` \| `recursive` \| `semantic`. |
| `TC_CHUNK_SIZE` / `TC_CHUNK_OVERLAP` | `500` / `80` | Chunk sizing in characters. |
| `TC_HYBRID_TOP_K` / `TC_FINAL_TOP_K` / `TC_RRF_K` | `12` / `4` / `60` | Hybrid retrieval & RRF parameters. |
| `TC_AGENT_MAX_ITERATIONS` | `6` | Max ReAct steps per turn. |
| `TC_AGENT_MAX_INPUT_CHARS` | `5000` | Guardrail input length limit. |
| `TC_RATE_LIMIT_REQUESTS` / `TC_RATE_LIMIT_REFILL` | `100` / `10.0` | Per-client token bucket capacity & refill/sec. |
| `TC_STT_MODEL` | `whisper-large-v3-turbo` | Speech-to-text model for `/agent/transcribe`. |
| `TC_TTS_PROVIDER` / `TC_TTS_VOICE` | `edge` / `en-US-AriaNeural` | Server TTS provider (`edge` \| `none`) and voice. |

---

## Running Tests

```bash
ruff check app scripts tests
pytest -q
```
All **123 tests** are fully hermetic — using `HashEmbedder`, `FakeGenerator`, and scripted fake OpenAI clients with zero network calls or model downloads.

---

## Eval-Driven Workflow

```bash
# 1. Baseline
make eval

# 2. Change ONE thing (e.g., chunk size, retrieval k, prompt) and re-index
make index && make eval

# 3. Verify no regressions before merging
make gate          # retrieval + agent e2e + conversation + finetune replay
make drift-check   # trend bands vs evals/drift_baseline.json
```

See [docs/EVALS.md](docs/EVALS.md), [docs/FINETUNE.md](docs/FINETUNE.md), and [docs/PHASE3.md](docs/PHASE3.md) for the full evaluation, fine-tuning, and serving contracts.

---

## Docker

```bash
docker compose up --build
# App & API available on http://localhost:8000
```

---

## License

MIT — use freely for learning, portfolio, or production.
