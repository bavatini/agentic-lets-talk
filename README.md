
# Let's Talk - Agentic Conversation Platform

**Powered by Bavatini, an Intelligent Professional Assistant.**

Bavatini is designed to bridge your professional work and everyday personal life seamlessly. Powered by an advanced Agentic Platform, Bavatini goes beyond passive chat responses to act as a proactive digital partner. Whether you are leading complex workplace projects or organizing daily personal routines, it dynamically retrieves context from documents, emails, calendars, and live sources to support information synthesis, planning, scheduling, task execution, and reporting—giving you back time and mental clarity.

---

## Project Structure

```text
lets-talk/
├── data/
│   ├── dataset/
│   │   ├── faq/                        <- Built-in FAQ knowledge documents
│   │   │   ├── features/               <- Includes text_to_speech.txt
│   │   │   ├── product/
│   │   │   └── troubleshooting/
│   │   ├── system/                     <- Runtime configuration JSON files
│   │   │   ├── edge_cases.json         <- Conversational edge cases & language ability
│   │   │   ├── policies.json           <- Deterministic AI policy rules
│   │   │   └── suggestions.json        <- Welcome-screen suggestions
│   │   └── records/                    <- Approved manual uploads
│   ├── prompts/
│   │   ├── system.txt                  <- Runtime assistant system prompt
│   │   ├── user_template.txt           <- Runtime assistant user template
│   │   ├── extraction.txt              <- Base OCR extraction prompt
│   │   └── cooking/                    <- Category-learned OCR prompts
│   ├── index_store/                    <- Auto-created persistent vector index
│   └── tts_cache/                      <- Auto-created bounded TTS audio cache
├── notebooks/                          <- Optional exploration and learning notebooks
├── src/
│   ├── core/                           <- **Settings, logging, LLM/ML clients, gateway, text/table utils**
│   │   ├── settings.py                 <- Configuration, ports, bind host, CORS origins, data paths
│   │   ├── issue_logging.py            <- Shared privacy-safe runtime logging
│   │   ├── llm.py                      <- OpenAI-compatible LLM client factory
│   │   ├── semantic.py                 <- Local embedding & reranker model factories
│   │   ├── gateway.py                  <- AIGateway & resilient parse_json_object()
│   │   └── text_utils.py               <- Shared VN diacritic folding & GFM table helpers
│   ├── guardrails/                     <- **Policy guard, edge cases & judge-gated learning**
│   │   ├── input_guard.py              <- Deterministic pre-LLM moderation
│   │   ├── edge_cases.py               <- EN/VI conversational fast paths & language ability
│   │   ├── policy_learning.py          <- Judge-gated policy proposals (hashed, >= 0.95)
│   │   └── edge_learning.py            <- Learn-it parser & judge-gated edge proposals (>= 0.90)
│   ├── rag/                            <- **Knowledge & Hybrid RAG engine**
│   │   ├── documents.py                <- Section-aware cleaning, chunking & checksum
│   │   ├── indexer.py                  <- Persistent ChromaDB + BM25 index (category-scoped IDs)
│   │   ├── retriever.py                <- Hybrid BM25 + semantic RRF & reranking (empty-safe)
│   │   ├── generation.py               <- Citation-validated generation & retry
│   │   ├── pipeline.py                 <- Slim precedence router & specialist prompt builder
│   │   ├── engine.py                   <- RAGEngine facade & singleton getter
│   │   ├── feedback.py                 <- Review queue & approved correction export
│   │   ├── observability.py            <- Structured query telemetry
│   │   └── evaluation.py               <- Executable golden-set evaluation
│   ├── documents/                      <- **Ingestion, OCR, search, reader & SQL tool**
│   │   ├── ocr.py                      <- Vision OCR, 5-page PDF chunking & GFM normalizer
│   │   ├── store.py                    <- HITL SQLite staging, diffs, approval & cleanup
│   │   ├── search.py                   <- EN/VI open-file parser & tiered accent-folded search
│   │   ├── reader.py                   <- LLM-bypass large-doc reader & table-aware pagination
│   │   ├── prompt_learner.py           <- Category-learned OCR prompt synthesis
│   │   └── sql_tool.py                 <- Allowlisted aggregate COUNT(*) SQL tool
│   ├── housekeeper/                    <- **Operations & safe retention**
│   │   ├── parser.py                   <- EN/VI housekeeper command parser & scopes
│   │   ├── formatters.py               <- Localized Markdown report/preview formatters
│   │   └── service.py                  <- Two-step retention executor & non-destructive VACUUM
│   ├── agent/                          <- Backward-compatible module aliases to the components above
│   ├── api/                            <- **FastAPI gateway, routers, chat DB & TTS**
│   │   ├── conn.py                     <- App composition, lifespan, tight CORS & middleware
│   │   ├── routers/                    <- Domain APIRouters (query, datasets, housekeeper, tts)
│   │   ├── chat_history.py             <- SQLite chat persistence (ON DELETE CASCADE)
│   │   └── tts_service.py              <- Edge TTS provider & bounded LRU disk cache
│   └── frontend/                       <- **Starlette-wrapped Streamlit UI**
│       ├── assets/                     <- Logos, wordmarks, favicons, and icons
│       ├── styles/
│       │   └── converse.css            <- Light/dark theme and responsive styles
│       ├── components/
│       │   ├── bridge.py               <- Single-source host/iframe JS bridge generator
│       │   ├── converse.py             <- Chat, welcome, TTS controls, and async requests
│       │   ├── sidebar.py              <- Conversations, inline rename, and theme control
│       │   ├── specialist.py           <- Multi-specialist selector & history isolation
│       │   ├── upload.py               <- OCR upload, inline edit, and approval drawer
│       │   ├── state.py                <- Session and chat persistence
│       │   └── ui.py                   <- Shared assets, ASGI boot HTML & shell helpers
│       ├── app.py                      <- Pure Streamlit render entry point
│       └── index.py                    <- Starlette ASGI boot entry point
├── tests/
├── .env.example
├── main.py                             <- START HERE — runs everything
└── requirements.txt
```

---

## Quickstart — 5 Steps

### Step 1 — Create a virtual environment

Open a terminal (in VS Code: Terminal -> New Terminal) / PowerShell and run:

```bash
py -m venv .venv                            # Init virtual environment
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
```

You should see `(.venv)` at the start of the prompt.

---

### Step 2 — Install dependencies and libraries

```bash
py -m pip install --upgrade pip             # Upgrade to the latest pip version
pip install -r requirements.txt             # This takes 3-5 minutes on first run.
```

---

### Step 3 — Create your .env file

- Copy `.env.example` to `.env`.
- Set `LLM_API_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.
- Change `LLM_MODEL` to use any model exposed by the configured provider.

```powershell
Copy-Item .env.example .env
```

Do not commit `.env`; use `.env.example` as the template.

---

### Step 4 — Set up an LLM API

**Configure an AI Model-compatible LLM API (cloud or local) in `.env`**

Get the LLM Model API Key from the provider and set `.env`

```text
LLM_API_BASE_URL=https://your-ai-model-provider.example/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=your-model-name
```

The template includes Gemini values for a ready example. `LLM_API_KEY` may be omitted for local providers that do not require authentication.

The embedding and reranking models are downloaded from Hugging Face on the first run. Their repositories are public, so a Hugging Face token is not required.
If downloads are rate-limited, create a read-only token at <https://huggingface.co/settings/tokens> and add it to `.env` as `HF_TOKEN`.
The tokenizer also downloads its encoding data on the first index build.

*To use Ollama instead, make sure Ollama is running and configure:*

```text
LLM_API_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:1.5b
```

Pull the selected Ollama model before starting the app:

```powershell
ollama pull qwen2.5:1.5b
```

---

### Step 5 — Launch the app

```bash
python main.py                  # Runs everything together
```

#### Just re-run UI Layer

```bash
streamlit run src/frontend/index.py     # Restart Frontend
```

That is it. This single command:

- Starts the FastAPI backend on <http://bavatini-api:8001>
- Builds the document index on first run (~30 seconds)
- Starts the Streamlit UI layer on <http://bavatini-lets-talk:8501>
- Opens your browser automatically

#### Note

- First run: ~30 seconds to embed documents and build the index.
- Every run after: index loads from disk, starts in under 5 seconds.
To stop: press Ctrl+C in the terminal.

---

## RAG Development and Evaluation Workflow

1. Production logic is organized into 6 functional Components under `src/core/`, `src/guardrails/`, `src/rag/`, `src/documents/`, `src/housekeeper/`, and `src/api/` + `src/frontend/`. Backward-compatible aliases remain under `src/agent/`.

2. Imports formerly under `app.core` and `app.backend` now use `src.agent` and `src.api`, respectively.

3. Use `src.api.conn:app` as the API entry point and `src/frontend/index.py` as the Streamlit entry point.

4. When upgrading an existing checkout, move `app/query_log.jsonl` to `data/query_log.jsonl` before removing the old `app` directory. If the destination already exists, back up or merge the files first.

5. Query logs contain questions and answer excerpts and are excluded from Git.

6. The notebooks are optional exploration and learning references. Running them is not required to build, start, evaluate, or operate the application.

7. This is a retrieval-and-validation workflow, not base-model training or fine-tuning.

### Manual OCR dataset uploads

The Streamlit **Upload Document** drawer, opened from the chat composer,
supports single and multi-file uploads (`POST /datasets/imports` and
`POST /datasets/imports/batch`) for PNG, JPEG, PDF, TXT, CSV, and Markdown files.
A searchable **Category** selector lets you pick an existing category or type a
new one, and a live extraction percentage displays inline for one or more files. The
configured Gemini-compatible vision model:

1. OCRs each upload using schema-constrained extraction (with an automatic
   `json_object` retry fallback) and category-learned extraction prompts under
   `data/prompts/cooking/<category>.txt`, which are updated automatically from
   approved records. Multilingual and Vietnamese documents are supported: the
   original language, diacritics/tone marks, and Vietnamese filenames are
   preserved end-to-end (including NFC normalization and UTF-8 / UTF-16 / CP1258
   text decoding).
2. Automatically stages duplicate uploads for review-and-replace in the UI
   (API callers can optionally pass `allow_duplicate=false` to reject exact
   SHA-256 duplicates within the same category with HTTP `409` before OCR).
3. Matches the stable `record_key` against pending and approved records:
   re-extracting a pending record replaces the old pending draft automatically,
   while matching an approved record computes field-level differences (`old → new`)
   and displays a replacement warning in the review card before approval.
4. Supports inline editing of staged extractions with Undo/Redo/Cancel/Save
   (`PUT /datasets/imports/{import_id}`) and single or batch approve/reject
   (`POST /datasets/imports/{import_id}/review`,
   `POST /datasets/imports/review-batch`), with an optional **Learning prompt**
   on approval (for example, `"Learn this standard"`, `"Apply this template"`, or
   `"Learn and Apply this template"`) that is persisted into
   `data/prompts/cooking/<category>.txt` for future extractions.
5. Writes approved content as section-aware text into
   `data/dataset/records/<category>/<original-name>.txt` and refreshes ChromaDB,
   BGE embeddings, BM25, and reranking. The original uploaded extension is
   replaced with `.txt`; the filename stem and category are preserved.
6. Persists approval events in `data/upload_audit.jsonl` and
   `data/manual_uploads.sqlite3`. Rejected and superseded upload artifacts are
   cleaned up automatically; run `.\.venv\Scripts\python.exe -m src.documents.store`
   (or the legacy `src.agent.ingestion.store` alias) to compact local upload/chat storage.

Built-in knowledge belongs under `data/dataset/faq/<category>/`. Approved
manual uploads belong under `data/dataset/records/<category>/`. Existing approved
records using legacy locations are reconciled to this structure when the
application starts.

Original approved files remain in `data/uploads/<category>/<YYYYMMDDHHMMSS><hash>/`
(legacy flat folders are migrated automatically on startup) for audit and inline preview
via `GET /datasets/imports/{import_id}/file`. Source citations for uploaded
documents render as clickable links in chat answers, and `"Open <title or filename>"`
or `"Read <title or filename>"` commands retrieve the full document verbatim
(showing clickable disambiguation options when multiple files match). Very large
approved documents opened with `"Open <file>"` or `"Mở <file>"` bypass LLM echoing
and render directly with an overview/table of contents, clickable section navigation,
table-aware pagination, and an original file attachment link.

Aggregate operational questions such as "How many pending dataset uploads are
there?" use an allowlisted SQL tool. The model cannot submit arbitrary SQL.

### Housekeeper (Audit & Clean Oldest Data/Records)

The built-in **Housekeeper** (`src/housekeeper/`) lets users
audit and safely remove the oldest approved records, pending/rejected/superseded
imports, orphan uploads, chat history, JSONL logs, and TTS cache directly from
the chat input (English and Vietnamese) or via HTTP endpoints:

- **Audit examples:** `"Housekeeper audit"`, `"Audit oldest 5 records"`,
  `"Kiểm tra 5 bản ghi cũ nhất"`, `"Audit orphan uploads"`, `"Check logs older than 30 days"`.
- **Clean examples (always two-step dry-run preview + confirmation):**
  `"Clean oldest 3 records"`, `"Delete the oldest record in png-finance-2025"`,
  `"Xóa 2 bản ghi cũ nhất"`, `"Clean chats older than 7 days"`,
  `"Delete this conversation"` / `"Xóa cuộc trò chuyện này"`,
  `"Delete conversation North Star"` / `"Xóa cuộc trò chuyện PNG"`,
  `"Clean logs keep latest 100"`, `"Clean orphan uploads"`, `"Compact storage"`.
- Chat-triggered deletions **never** execute immediately: they return a preview
  listing the exact matched items plus clickable **Confirm** / **Cancel** buttons
  pinned to a short-lived token (`Confirm housekeeper <token>` /
  `Xác nhận dọn dẹp <token>`). Unbounded requests (e.g., `"Clean oldest records"`
  without a count or age filter) require choosing a safe limit first. Recently
  active chats are automatically protected, and `data/dataset/faq/` and
  `data/dataset/system/` are never touched.
- **REST endpoints:** `GET /housekeeper/audit` (read-only) and
  `POST /housekeeper/clean` (`dry_run=true` by default; refreshes ChromaDB/BM25
  automatically when approved records are deleted).

Treat local data paths as sensitive and restrict access to the machine running
the application.

### Text-to-Speech (Voice Playback)

Let's Talk includes built-in Text-to-Speech (TTS) powered by
`src/api/tts_service.py` (`edge-tts` / Microsoft Edge Neural Voices) via
`POST /tts`.

- Supports **75 languages** across **142 regional locales** (default voice
  `en-US-AriaNeural`, default speed `0.9x`, valid range `0.5`–`2.0`).
- Each assistant answer provides inline playback controls: play/pause/resume,
  stop, rewind/forward 10 seconds, and pitch-preserved speed cycling
  (`0.75x`, `0.9x`, `1x`, `1.25x`, `1.5x`, `1.75x`, `2x`).
- Cleans Markdown, `Source:` citation lines, introductory transitions, and
  trailing filler before synthesis (truncated cleanly at 5,000 characters).
- Caches up to 20 recent answers in the browser and persists synthesized audio
  in a bounded LRU disk cache under `data/tts_cache/` (configurable via
  `TTS_CACHE_MAX_MB` and `TTS_CACHE_MAX_FILES`).
- Requires an internet connection for the default Edge backend (`TTS_BACKEND=edge`).
  `TTS_BACKEND=local` is reserved as an unimplemented placeholder returning HTTP `503`.
- Language capability questions (for example, "Can you speak Vietnamese?") are
  handled by the `language_ability` fast path in
  `data/dataset/system/edge_cases.json` and cite `text_to_speech`.

### Technical Architecture Overview (6 Functional Components)

```mermaid
flowchart TB
    subgraph C6["Component 6 — Delivery Layer (src/api/, src/frontend/)"]
        ui["Streamlit ASGI Shell + Single bridge.py + Workspace & Upload Drawer"]
        routers["FastAPI conn.py (lifespan + tight CORS) + Routers (query, datasets, housekeeper, tts)"]
        tts["tts_service.py & chat_history.py"]
    end
    subgraph C2["Component 2 — Guardrails & Fast Paths (src/guardrails/)"]
        guard["input_guard · edge_cases (EN & VI) · policy_learning · edge_learning"]
    end
    subgraph C3["Component 3 — Knowledge & Hybrid RAG (src/rag/)"]
        rag["documents · indexer (scoped IDs) · retriever (empty-safe) · generation · pipeline · engine · feedback · eval"]
    end
    subgraph C4["Component 4 — Documents & Large-Doc Reader (src/documents/)"]
        docs["ocr · store · search · reader · prompt_learner · sql_tool"]
    end
    subgraph C5["Component 5 — Operations & Retention (src/housekeeper/)"]
        hk["parser · formatters · service"]
    end
    subgraph C1["Component 1 — Core Platform & Shared Utils (src/core/)"]
        core["settings · issue_logging · llm · semantic · gateway · text_utils"]
    end

    ui --> routers
    ui --> tts
    routers --> guard
    routers --> docs
    routers --> hk
    routers --> rag
    routers --> tts
    guard --> rag
    docs --> rag
    hk --> docs
    hk --> rag
    guard --> core
    rag --> core
    docs --> core
    hk --> core
    routers --> core
```

| Responsibility | Python module |
| ---------------- | --------------- |
| Core settings, logging, LLM/ML clients, `AIGateway`, text/table utils | `src/core/` (`settings.py`, `issue_logging.py`, `llm.py`, `semantic.py`, `gateway.py`, `text_utils.py`) |
| Deterministic policy guard, EN/VI edge cases, judge-gated learning | `src/guardrails/` (`input_guard.py`, `edge_cases.py`, `policy_learning.py`, `edge_learning.py`) |
| Dataset cleaning, chunking, persistent vector + BM25 index | `src/rag/documents.py`, `src/rag/indexer.py` |
| Hybrid BM25 + semantic retrieval, RRF, and reranking | `src/rag/retriever.py` |
| Generation, citation validation, confidence, orchestration | `src/rag/generation.py`, `src/rag/pipeline.py`, `src/rag/engine.py` |
| Evaluation, observability, and human feedback | `src/rag/evaluation.py`, `src/rag/observability.py`, `src/rag/feedback.py` |
| Vision OCR, HITL upload store, category prompt learner, large-doc search/reader, allowlisted SQL tool | `src/documents/` (`ocr.py`, `store.py`, `prompt_learner.py`, `search.py`, `reader.py`, `sql_tool.py`) |
| Operations & two-step retention (Housekeeper) | `src/housekeeper/` (`parser.py`, `formatters.py`, `service.py`) |
| FastAPI gateway, domain routers, chat history & TTS | `src/api/conn.py`, `src/api/routers/`, `src/api/chat_history.py`, `src/api/tts_service.py` |
| Starlette ASGI Streamlit shell & single-source JS bridge | `src/frontend/index.py`, `src/frontend/components/bridge.py`, `src/frontend/components/ui.py` |

> **Backward compatibility:** 1-to-1 `sys.modules` alias shims under `src/agent/` continue to forward legacy import paths to the canonical Component modules above.

- Conversational edge cases and language capability responses are configured in `data/dataset/system/edge_cases.json`. Each category supports exact `phrases`, phrase-specific `answers`, regular-expression `patterns`, and a default `answer`.
- Welcome-screen suggestions are configured in `data/dataset/system/suggestions.json` and reload automatically when the file changes.
- Explicit user learning commands starting or ending with `Learn it` (for example, `Learn it: <phrase> => <answer>` or phrase-only forms) are routed before retrieval, validated by an independent model-as-judge, and applied as phrase-specific entries in `data/dataset/system/edge_cases.json` only when approved with confidence of at least `0.90`.
- Ambiguous responses that include `Option: ...` lines are rendered as interactive clarification buttons in the chat UI.
- The configuration files reload automatically when changed, so greetings, farewells, gratitude, motivation, disappointment, noise, and off-topic responses can be updated without changing Python code.

- AI policy enforcement is configured separately in `data/dataset/system/policies.json` and executed by `src/guardrails/input_guard.py`.
Provider access for RAG generation and background learning is centralized in `src/core/gateway.py`.
- Unmatched user input is evaluated asynchronously for possible new policy patterns. Proposals are stored in `data/policy_proposals.jsonl` without the raw question, independently judged, and applied only when confidence is at least `0.95`.

- When a question has no relevant documentation, the LLM also classifies it in a background thread. Candidate conversational edge cases are deduplicated into `data/edge_case_proposals.jsonl`.
- A separate model-as-judge prompt validates the category, phrase fidelity, response safety, and absence of factual or account intent.
Proposals judged valid with confidence of at least `0.90` are marked `approved: true`; the next query adds them to `data/dataset/system/edge_cases.json`.
Judge reason and confidence remain in the queue for audit. Rejected proposals retain `approved: false`.

- Low-confidence, non-noise questions are automatically deduplicated into `data/review_queue.jsonl`.
- A maintainer can record trusted human review decisions with `save_feedback()` in `src/rag/feedback.py`.
- Reviewed edits are stored in `data/feedback.jsonl` and exported into `data/dataset/faq/product/reviewed_answers.txt`.
- The next query detects the change and refreshes the vector index, so approved corrections become retrievable without restarting the application.

### Execution Instructions

**Step 1.** Configure the provider values in `.env`.

**Step 2.** Build or refresh the persistent index:

```powershell
.\.venv\Scripts\python.exe -m src.rag.indexer
```

**Step 3.** Run the retrieval and answer evaluation workflow

```powershell
.\.venv\Scripts\python.exe -m src.rag.evaluation
```

**Step 4.** Start the production API and UI

```powershell
.\.venv\Scripts\python.exe main.py
```

The index automatically rebuilds when files under `data/dataset/` change. Add failing production questions to `DEFAULT_GOLDEN_SET` in `src/rag/evaluation.py` or load review-derived cases with `feedback_to_golden()` from `src/rag/feedback.py`.

## Result & Performance Evaluation

### Latest executable evaluation

- **Evaluation date:** 2026-12-22
- **Runner:** `src/rag/evaluation.py`
- **Model:** `gemini-3.5-flash`
- **Index:** 47 chunks loaded from the persistent ChromaDB index
- **Evaluation set:** 2 pricing-policy golden cases

| Metric | Result | Definition |
| --- | ---: | --- |
| Retrieval precision/hit rate | **1.000** | Expected source document appears in the retrieved and reranked result set |
| Answer correctness | **1.000** | Generated answer contains at least one expected answer phrase |
| Retrieval misses | **0** | Cases where the expected source was not retrieved |
| Correctness failures | **0** | Cases where the answer omitted all expected phrases |

```text
{'precision': 1.0, 'misses': []}
{'correctness': 1.0, 'failures': []}
```

### Evaluated cases

| Question | Expected source | Expected answer evidence | Result |
| --- | --- | --- | --- |
| How many projects on the free tier? | `free_tier_limits` | `3 active projects` | Pass |
| Does the free tier include Jira integration? | `free_tier_limits` | `Pro or Enterprise` | Pass |

### Reproduce

```powershell
.\.venv\Scripts\python.exe -m src.rag.evaluation
```

### Interpretation and limitations

The result confirms that the current pricing scenarios retrieve the intended source
and produce the expected factual phrases. It is a small, local regression
baseline rather than a statistically representative quality benchmark.

- Retrieval is reported as a document-level hit rate because every case has one
  expected document; it is not mean average precision or recall at the chunk level.
- Answer correctness is phrase containment, not semantic equivalence, factuality,
  groundedness, or citation correctness.
- The current set contains two cases and should be expanded before using the
  score as a release-quality gate.
- Ragas faithfulness/relevance metrics and a separate independent LLM-judge
  report are not included in this executable result yet. The teaching notebook
  can be used for Ragas experiments, but it is not part of the production
  evaluation command.

Add regression cases to `DEFAULT_GOLDEN_SET` when production questions fail,
and include edge cases from approved feedback through `feedback_to_golden()`.
Future evaluation reports should record faithfulness, context precision/recall,
answer relevance, citation validity, latency, and independent-judge agreement.

---

## What You Will See (User Interface)

The chatbot opens in your browser at <http://bavatini-lets-talk:8501>

- Type any question in the chat box or click a welcome-screen suggestion loaded from `data/dataset/system/suggestions.json`
- Answers are grounded in built-in system docs and approved uploaded documents
- Each answer shows the source document (clickable for uploaded files), confidence level, and inline Text-to-Speech playback controls
- Reuse any previous question with the quick copy-to-input button on user message bubbles
- Switch between light and dark themes using the toolbar toggle (persisted in browser storage/cookies)
- Open the **Upload Document** drawer from the composer to stage, edit, preview, approve, or reject uploaded documents (with a live extraction percentage indicator for single and multi-file extraction)
- Click the top-right **account icon** to select a specialist agent (**General Assistant** and **Finance Assistant** are enabled at the top with individual chat history lists; **Project Assistant**, **Product Assistant**, and **Marketing Assistant** are currently disabled)
- Chat history is saved locally in plaintext in `data/chat_history.sqlite3`, shared by all users of this app instance, and excluded from Git. Use the **My conversations** sidebar to search or reopen a chat; **New conversation** starts a separate conversation.

Try these:

- How many projects can I have on the free tier?
- How much does the Pro plan cost?
- Does the free tier include Jira integration?
- Can I recover a deleted task?
- What happens if I forget my password?

*The API docs are also available at* <http://bavatini-api:8001/docs>

---

## Switching Models

The application accepts any OpenAI-compatible API through these variables:

| Variable | Purpose |
| --------- | -------- |
| `LLM_API_BASE_URL` | Provider API base URL |
| `LLM_API_KEY` | API key, or omit for a provider that requires no authentication |
| `LLM_MODEL` | Model name exposed by the provider |
| `HF_TOKEN` | Optional Hugging Face token for higher model-download rate limits |
| `API_HOST` | Optional FastAPI backend hostname (default `bavatini-api`) |
| `FRONTEND_HOST` | Optional Streamlit UI hostname (default `bavatini-lets-talk`) |
| `API_PORT` | Optional FastAPI backend port (default `8001`) |
| `STREAMLIT_PORT` | Optional Streamlit UI port (default `8501`) |
| `TTS_BACKEND` | Optional TTS backend (`edge` by default; `local` is a placeholder returning HTTP `503`) |
| `TTS_DEFAULT_VOICE` | Optional default non-Vietnamese TTS voice (default `en-US-AriaNeural`) |
| `TTS_VI_VOICE` | Optional Vietnamese TTS voice auto-selected for Vietnamese text (default `vi-VN-HoaiMyNeural`) |
| `TTS_CACHE_MAX_MB` | Optional max size in MB for `data/tts_cache/` (default `50`) |
| `TTS_CACHE_MAX_FILES` | Optional max cached audio files in `data/tts_cache/` (default `200`) |

---

## Adapting to Your Own Domain

| What to change | Where |
| -------------- | ------- |
| System documents | Add `.txt` files under `data/dataset/faq/<category>/` |
| Uploaded documents | Use the **Upload Document** drawer; approved files are stored under `data/dataset/records/<category>/` |
| Welcome suggestions | Edit `data/dataset/system/suggestions.json` |
| Edge cases & policies | Edit `data/dataset/system/edge_cases.json` and `data/dataset/system/policies.json` |
| OCR extraction prompts | Edit base prompt `data/prompts/extraction.txt`; category-learned prompts are stored under `data/prompts/cooking/` (via `PROMPT_VERSION` in `src/core/settings.py`) |
| Chunk size | `CHUNK_SIZE` in `src/core/settings.py` (300 for short support documents, 600 for longer docs) |
| Product name | `product_name=` in `src/rag/pipeline.py` `query()` method |
| Persona + rules | Edit `data/prompts/system.txt` and `data/prompts/user_template.txt` |
| Collection name | `COLLECTION_NAME` in `src/core/settings.py` |

After changing documents: delete the data/index_store/chroma_db folder.
The index will be rebuilt automatically on the next launch.

---

## Troubleshooting

Application startup failures, API errors, and chatbot request errors are recorded in `issue.log` at the project root. Entries include timestamps, process IDs, and error categories or HTTP status codes, but not questions, answers, or API keys.
The file is created when the application starts and is excluded from Git.

| Problem | Fix |
| ------- | --- |
| `(.venv)` not showing | Run `.\.venv\Scripts\activate` again |
| ModuleNotFoundError | Run pip install -r requirements.txt |
| No API key found error | Check .env exists, and key has no extra spaces |
| Browser does not open | Go to <http://bavatini-lets-talk:8501> manually |
| Port already in use | Set `API_PORT` / `STREAMLIT_PORT` in `.env`, or stop the conflicting process |
| 503 model or endpoint not found | For Gemini, set `LLM_API_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` and verify `LLM_MODEL`; restart the app after editing `.env`. |
| Index builds every time | Do not delete data/index_store/ between runs |
| Slow first startup | Normal — embedding ~30 docs takes ~30 seconds once |

---

## Teaching Notebooks - using for demonstration and researching functions

\- Demonstrations
\- Data exploration
\- Evaluation reports
\- Experiments and debugging
\- Human-review workflows

The notebooks/ folder contains 9 step-by-step notebooks that walk through building this system from scratch, one concept at a time. Open them in Jupyter Lab or upload to Google Colab for cloud computing

**Jupyter Lab**
Install lib and use directly

```bash
    pip install jupyterlab
    jupyter lab

```

**Or upload them to Google Colab**
URL: <https://colab.research.google.com/>

---
