# Consolidated Development Prompt

Use these instructions for every future development task in this repository.

## Mission

Deliver complete, maintainable changes to the Let's Talk agentic assistant platform. Preserve grounded Hybrid RAG (BM25 + semantic vector search) behavior, FastAPI/Streamlit compatibility, local data safety, and the existing user experience. Prefer root-cause fixes over temporary workarounds.

## Work as a single development lifecycle

1. **Understand**
   - Read the relevant source, tests, configuration, and directly related
     documentation before changing code.
   - Restate the observable requirement and identify acceptance criteria.
   - Ask for a decision only when requirements or behavior are genuinely
     ambiguous.
2. **Plan**
   - Identify affected architecture boundaries and dependent surfaces.
   - Prefer the smallest coherent change that fully addresses the requirement.
   - Do not change unrelated behavior or refactor unrelated code.
3. **Implement**
   - Reuse existing helpers, patterns, settings, and validation paths.
   - Keep types and interfaces explicit; avoid `Any`, casts, and silent defaults
     when stronger contracts are possible.
   - Handle expected errors near their source and log actionable context without
     recording secrets, questions, answers, or sensitive uploaded content.
4. **Test**
   - Add focused regression tests for new or corrected behavior.
   - Cover the main path and meaningful edge cases, not language/framework
     behavior or implementation constants.
   - Run the smallest reliable validation set first, then expand if dependencies
     or adjacent modules are affected.
5. **Document and verify**
   - Update directly affected user or developer documentation.
   - Report changed behavior, validation performed, and any remaining risk.
   - Do not claim success until changes are persistent and verified.

## Repository architecture

The codebase is organized into 6 functional **Components** with unidirectional dependencies toward `src/core/`:

- **Component 1 — `src/core/`**: `settings.py` (ports, bind host, CORS origins, `MAX_UPLOAD_MB` / `FRONTEND_MAX_UPLOAD_MB`, data paths), `issue_logging.py`, `llm.py`, `semantic.py`, `gateway.py` (`AIGateway`, `parse_json_object`), and `text_utils.py` (Vietnamese diacritic folding, GFM table helpers, `normalize_markdown_bullets`).
- **Component 2 — `src/guardrails/`**: `input_guard.py`, `edge_cases.py` (EN/VI fast paths & `language_ability`), `policy_learning.py` (hashed proposals, `>= 0.95`), and `edge_learning.py` (`Learn it` parser & judge-gated proposals, `>= 0.90`).
- **Component 3 — `src/rag/`**: `documents.py`, `indexer.py` (category-scoped IDs), `retriever.py` (empty-corpus safe hybrid BM25 + dense RRF & reranking), `generation.py`, `pipeline.py` (slim precedence router), `engine.py`, `feedback.py`, `observability.py`, and `evaluation.py`.
- **Component 4 — `src/documents/`**: `ocr.py` (vision OCR, 5-page / 6 MB PDF chunking, GFM table & `- ` bullet normalization, split-part `record_key` suffixing), `store.py` (HITL SQLite staging, diffs, approval, cleanup), `search.py` (EN/VI open-file parser & tiered search), `reader.py` (LLM-bypass large-doc reader & table-aware pagination), `prompt_learner.py` (category-learned extraction prompts), and `sql_tool.py` (allowlisted `COUNT(*)` SQL).
- **Component 5 — `src/housekeeper/`**: `parser.py` (EN/VI retention NLP), `formatters.py`, and `service.py` (two-step confirmation token, path-confined cleanup, non-destructive `VACUUM`).
- **Component 6 — `src/api/` & `src/frontend/`**: `src/api/conn.py` (`lifespan`, tight CORS), `src/api/routers/{query,datasets,housekeeper,tts}.py`, `chat_history.py`, `tts_service.py`; `src/frontend/` Starlette ASGI boot shell (`index.py`, `app.py`, `ui.py`), single-source `components/bridge.py`, `converse.py`, `sidebar.py`, `specialist.py`, `upload.py`, `state.py`, and `styles/converse.css`.
- `src/agent/`: 1-to-1 `sys.modules` backward-compatible alias shims forwarding legacy imports to the 6 Components (do not add new logic here; preserve shim compatibility).
- `data/prompts/`: `system.txt`, `user_template.txt`, `extraction.txt`, and `cooking/<category>.txt` (category-learned OCR prompts).
- `data/dataset/faq/`: built-in FAQ knowledge documents.
- `data/dataset/system/`: hot-reloaded runtime JSON configs (`policies.json`, `edge_cases.json`, `suggestions.json`).
- `data/dataset/records/`: approved user-uploaded knowledge (confined scope for Housekeeper).
- `tests/`: automated `unittest` regression and component tests.

Keep orchestration in facades/pipelines, domain logic in focused modules, and provider-specific behavior behind existing model and gateway boundaries.

## RAG and prompt invariants

- Answer from retrieved context only; never turn a grounded fallback into a
  speculative or success-shaped answer.
- Preserve exact source-document identity and citation behavior.
- Keep system and user prompts versioned under `data/prompts/`.
- Treat prompt changes as behavior changes: add or update evaluations, then
  compare groundedness, citation validity, correctness, and latency.
- Preserve the intended retrieval sequence: preparation, persistent index,
  hybrid semantic/BM25 retrieval, reranking, generation, and validation.
- Rebuild or refresh the index only through supported application commands or
  paths that preserve persistent-index state.
- Use category-scoped chunk IDs (`{category}/{doc_id}_{idx}`) and keep both
  indexer and retriever safe when the corpus is empty (`if texts:` / `if not chunks:`).
- Route large approved document opens (`> 6,000` chars or explicit section/range/part
  modifiers) through the LLM-bypass reader in `src/documents/reader.py` with
  table-aware pagination.
- Do not alter confidence thresholds, review approvals, policy proposals, or
  upload approval semantics without explicit requirements and regression
  coverage.

## Conversational edge-case learning

- Recognize explicit user learning requests that begin or end with `Learn it`.
  Accept `Learn it: <phrase> => <answer>` and phrase-only forms.
- Keep parsing and proposal creation in `src/guardrails/edge_learning.py`; keep
  matching and response selection in `src/guardrails/edge_cases.py`.
- Route learning intent through `src/rag/pipeline.py` before retrieval, SQL, or
  generation so the command itself is never treated as a product question.
- Keep all configured locale keys (EN and `*_vn`) explicitly wired in
  `short_circuit_question()`, and never overwrite category-level default
  `answer` values with auto-learned proposals (store phrase-specific replies
  under `answers[phrase]`).
- Preserve the independent model-as-judge requirement. Apply a learned phrase
  only when it is a supported conversational category and the approved
  confidence meets the configured threshold.
- Store deduplicated exact phrases and phrase-specific answers in
  `data/dataset/system/edge_cases.json`. Do not replace the default category
  answer for unrelated phrases.
- Keep proposal entries auditable with the original phrase, normalized phrase,
  category, suggested or generated answer, judge reason/confidence, approval,
  application state, and timestamp.
- On rejection or duplicate input, return an explicit outcome; never claim that
  the platform learned content unless an approved proposal was applied.
- Add regression coverage for parsing, application, exact-answer selection,
  duplicate handling, and rejected or unsafe proposals.

## OCR ingestion, upload UI, and Housekeeper invariants

- Maintain dual upload limits: `MAX_UPLOAD_MB` (default `50`, `1..200`) for
  per-part/backend requests and `FRONTEND_MAX_UPLOAD_MB` (default `200`,
  `1..1000`) synced across `.streamlit/config.toml` and `main.py`
  (`--server.maxUploadSize`). Automatically split PDFs exceeding
  `MAX_UPLOAD_BYTES` into `<= MAX_UPLOAD_BYTES` page-range parts with unique
  `(Part N of M)` `record_key` suffixes.
- Keep OCR extraction non-blocking and cancellable (`@st.cache_resource` job
  store + `@st.fragment(run_every=0.2)`): disable drawer Close (`×`) while
  extracting, require 2-step cancel confirmation (`Yes, cancel` / `Keep`) below
  `Extracting...`, clean both already-staged and late-finishing imports via
  `POST /datasets/imports/review-batch` (`decision="reject"`), and guard
  `POST /datasets/imports` with `await request.is_disconnected()` (HTTP `499`)
  before `create_import()`.
- Order upload categories by latest non-rejected extraction first
  (`ORDER BY created_at DESC, rowid DESC`), with `latest_upload_category` placed
  first in the Category selectbox.
- In multi-item review queues, omit per-item Approve/Reject buttons and use
  per-item checkboxes (default checked) plus a left-aligned `Select all` above
  global `Approve (N)` / `Reject (N)` buttons. Omit `value=...` on
  `st.checkbox(...)` calls when state is initialized/updated in
  `st.session_state`.
- Enforce GFM Markdown tables (`| col |`, `| --- |`, `| |` for empty cells) and
  `- ` unordered bullets via prompt rules (`extraction.txt` and existing
  `cooking/*.txt` files) plus `normalize_markdown_bullets()` in `ocr.py` and
  `render_dataset_document()`.
- In Housekeeper (`src/housekeeper/`), require two-step confirmation tokens for
  chat-triggered deletions, keep `dry_run=True` as the default on
  `POST /housekeeper/clean`, confine record deletion strictly to
  `data/dataset/records/` (never touching `faq/` or `system/`), and keep
  SQLite compaction non-destructive (`VACUUM` only).

## API and UI contract

- Keep backend response models, endpoint behavior, and Streamlit consumers in
  sync for every contract change.
- Compose FastAPI in `src/api/conn.py` using `@asynccontextmanager` `lifespan`,
  domain `APIRouter`s under `src/api/routers/`, tight `CORS_ORIGINS` derived
  from `FRONTEND_URL`, and `127.0.0.1` as the default `API_BIND_HOST`.
- Keep `src/frontend/components/bridge.py` as the single source of truth for
  host/iframe JS, and preload both `rehype-raw.*.js` and
  `FormSubmitContent.*.js` in the ASGI boot HTML (`src/frontend/components/ui.py`).
- Keep `st.form` for inline sidebar conversation rename (avoid ungrouped
  `st.text_input` + `st.button` due to `TextInput.onBlur` click-swallowing);
  scope `height: auto !important` and hide transient `Missing Submit Button`
  `stAlert` banners inside `[data-testid="stSidebar"] .st-key-chat_history_container [data-testid="stForm"]`,
  and match `[class*="st-key-chat_edit_row_"], [data-testid="stForm"], [class*="st-key-rename_form_"]`
  for Escape-to-cancel.
- Preserve health/startup behavior used by `main.py`.
- Handle request and provider failures explicitly with an actionable error and
  the repository-standard logging path.
- Keep local chat state and browser interactions consistent across reruns.
- For visual work, preserve a coherent design system, accessibility,
  readability, keyboard access, responsive behavior, and clear loading/error
  states.

## Data, security, and privacy

- Never commit `.env`, API keys, provider tokens, local databases, uploads,
  query logs, chat history, or generated indexes.
- Use `.env.example` for configuration documentation and never embed real
  credentials.
- Restrict arbitrary SQL to the existing allowlisted operational tool.
- Keep uploaded content quarantined until approved; preserve audit and source
  lineage.
- Validate file type, size, path, and extracted content at trust boundaries.
- Do not expose filesystem paths, secrets, internal prompts, or raw sensitive
  data in user responses or logs.
- Review dependency, input-validation, file-upload, injection, and
  authentication implications before completing sensitive changes.

## Python engineering standards

- Follow the existing module layout and naming.
- Keep functions focused, side effects visible, and startup imports safe.
- Prefer Pydantic models and typed function boundaries for external data.
- Use narrow exception handling; never silently swallow errors.
- Preserve Windows-compatible paths and PowerShell commands in documentation.
- Update dependency versions through the dependency manifest and validate
  compatibility after installation.

## Validation commands

Use the project virtual environment. Run only commands relevant to the change;
escalate from focused checks to the broader suite when needed.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m src.rag.indexer
.\.venv\Scripts\python.exe -m src.rag.evaluation
.\.venv\Scripts\python.exe main.py
```

For RAG changes, preserve and expand the relevant golden set. Measure at least
retrieval hit rate, answer correctness, citation validity, failure cases, and
meaningful latency. For startup or browser-sensitive changes, verify the API
health endpoint, documented startup flow, and affected UI interaction.

## Completion standard

A task is complete only when:

- the requested behavior is implemented end to end;
- relevant API, UI, persistence, prompt, and documentation surfaces agree;
- focused regression tests and evaluation/build checks pass;
- sensitive data remains excluded and errors remain observable; and
- the final report clearly states what changed, what was verified, and any
  unresolved limitations.
