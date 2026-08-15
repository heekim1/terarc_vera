## Terarc Vera™

Terarc Vera™ is an AI-powered enterprise intelligence assistant for searching company knowledge, producing source-grounded answers, and linking users to the underlying documents.

## Current Scope

- UI exposes **Agentic Search** (combined mode): semantic corpus search plus **SQL catalog** queries when `catalog.sqlite` is present.
- Corpus ingest runs from configurable resource types into Chroma; catalog metadata is separate JSON/SQLite under `Catalog/`.

## Design and Architecture

Terarc Vera™ separates **metadata catalog** (SQLite, fast lists and counts) from **semantic corpus** (Chroma, full-text and evidence retrieval). Chat uses a **model stack** (chat LLM + embedding profile + Chroma directory) chosen per request. Ingest runs once at container start (or manually) and is incremental thereafter.

### Technology stack

| Layer | Components |
|-------|------------|
| **API** | FastAPI, Uvicorn (multi-worker), LangChain tools + SQL agent, LangGraph-style message payloads |
| **Chat** | Anthropic Claude and/or OpenAI (per stack in `model_registry.py`) |
| **Embeddings** | Hugging Face `all-MiniLM-L6-v2` (default) or OpenAI `text-embedding-3-small` |
| **Vector store** | Chroma persistent collections under `chroma_db/<profile-subdir>/` |
| **Catalog** | `catalog.json` → `catalog.sqlite` (`catalog_sqlite.py`) |
| **Extract** | PyMuPDF, Tesseract OCR, optional OpenAI vision (`pdf_extract/`, `poster_pipeline.py`) |
| **UI** | React + TypeScript + Vite (`agentic_ui/`) |
| **Auth** | JWT access/refresh (`auth.sqlite`), optional Entra / B2C exchange |

### Runtime topology (Docker)

```text
┌─────────────────┐     HTTPS/SSE      ┌──────────────────────────────────────┐
│  agentic-ui     │ ◄────────────────► │  agentic-ai (FastAPI :8000)          │
│  React :5173    │   Bearer JWT       │  entrypoint.sh:                     │
└─────────────────┘                    │    1) ingest.py (all profiles)       │
                                       │    2) uvicorn server:app             │
                                       └──────────┬───────────────────────────┘
                                                  │ bind mounts (all five required)
                    ┌─────────────────────────────┼─────────────────────────────┐
                    ▼                             ▼                             ▼
            terarc_vera_data/          terarc_vera_data/            terarc_vera_data/
            resources/                  chroma_db/                    Catalog/
            Auth/                       chat_rooms/
```

Compose service name for `exec` is **`agentic-ai`** (not the container name). Dev stack uses `docker-compose_dev.yml` (API often on port **8001**).

### Host data root (`terarc_vera_data/`)

All durable state lives **outside** the image, in one host directory that you bind-mount into the API container. If any of the five mounts is missing or pointed at the wrong folder, auth, catalog SQL, vector search, or chat rooms will fail or look empty.

**Rename an existing checkout and data directory safely:**

Stop the currently running Compose project **before** renaming. Otherwise its `restart: unless-stopped` containers can restart with the old project name and occupy the same ports.

```bash
cd /Users/users/Desktop/predsciquery
docker compose -f docker-compose_dev.yml down

cd /Users/users/Desktop
mv predsciquery terarc_vera
mv predsciquery_data terarc_vera_data

cd terarc_vera
docker compose -f docker-compose_dev.yml up -d --build
```

For Linux/AWS, use the same sequence with the appropriate parent directory and Compose file. The container mount targets (`/app/Auth`, `/app/Catalog`, `/app/chroma_db`, `/app/chat_rooms`, `/app/resources`) do not change.

**Create the skeleton once** (empty dirs are enough; ingest and auth create files on first use):

```bash
# Pick one host root and keep it consistent with docker-compose*.yml volumes
export TERARC_VERA_DATA=/path/to/terarc_vera_data

mkdir -p "$TERARC_VERA_DATA"/{Auth,Catalog,chroma_db,chat_rooms,resources}
mkdir -p "$TERARC_VERA_DATA"/resources/{Publication,Poster,Flyer,Guideline}/_bootstrap/{pdf,png,doc}
# Optional: remove the _bootstrap placeholders after you add real categories via Admin UI
```

**Required tree** (names are case-sensitive; match compose mounts exactly):

```text
terarc_vera_data/
├── Auth/
│   └── auth.sqlite                 # created by createsuperuser / first login
├── Catalog/
│   ├── catalog.json                # document metadata (ingest / scanner)
│   ├── catalog.sqlite              # SQL plane for sql_query (built from JSON)
│   ├── .corpus_reload_stamp        # touched after ingest/delete (workers reload clients)
│   └── .ingest_jobs/               # admin ingest job state (optional)
├── chroma_db/
│   ├── anthropic/                  # HuggingFace / default stack index (canonical)
│   ├── openai/
│   │   └── text-embedding-3-small/
│   └── huggingface/                # legacy; reads prefer anthropic/ when present
├── chat_rooms/
│   └── user-<id>/                  # per-user room JSON
│       └── <room-id>.json
└── resources/                      # RESOURCES_ROOT → /app/resources
    ├── .publications_pdf_embedded_files.json   # ingest trackers (auto-created)
    ├── .posters_pdf_embedded_files.json
    ├── .guideline_doc_embedded_files.json
    ├── …                           # other *_{pdf|png|doc}_embedded_files*.json
    ├── Publication/
    │   └── <Category>/             # e.g. journal, AACR-2025
    │       ├── pdf/  png/  doc/    # drop source files here
    │       └── out/{pdf|png|doc}/<document_id>/
    │           ├── extracted_text.md
    │           └── classifier.json
    ├── Poster/<Category>/…
    ├── Flyer/<Category>/…
    ├── Guideline/<Category>/…      # e.g. Internal-only
    └── Other/<Category>/…          # optional custom types
```

**Bind mounts (must stay 1:1)**

| Host path | Container path | Env / notes |
|-----------|----------------|-------------|
| `$TERARC_VERA_DATA/resources/` | `/app/resources` | `RESOURCES_ROOT=/app/resources` |
| `$TERARC_VERA_DATA/chroma_db/` | `/app/chroma_db` | Vector indexes; do not mount a nested profile alone |
| `$TERARC_VERA_DATA/Catalog/` | `/app/Catalog` | `CATALOG_DIR` default `/app/Catalog` |
| `$TERARC_VERA_DATA/Auth/` | `/app/Auth` | `AUTH_DB_PATH=/app/Auth/auth.sqlite` |
| `$TERARC_VERA_DATA/chat_rooms/` | `/app/chat_rooms` | Chat history JSON |

Set the **host** side in compose to your machine:

| Compose file | Typical host root |
|--------------|-------------------|
| `docker-compose_dev.yml` | `/Users/…/terarc_vera_data` (or your Mac/Linux path) |
| `docker-compose.yml` | `/home/…/terarc_vera_data` |
| `docker-compose_aws.yml` | `/home/pred-dev/terarc_vera_data` |

Example volume block (edit only the **left** path):

```yaml
volumes:
  - /path/to/terarc_vera_data/Auth:/app/Auth
  - /path/to/terarc_vera_data/Catalog:/app/Catalog
  - /path/to/terarc_vera_data/chroma_db:/app/chroma_db
  - /path/to/terarc_vera_data/chat_rooms:/app/chat_rooms
  - /path/to/terarc_vera_data/resources:/app/resources
```

**Deploy checklist (avoid data association errors)**

1. Host root exists and contains exactly those five top-level dirs (`Auth`, `Catalog`, `chroma_db`, `chat_rooms`, `resources`).
2. Compose left-hand paths all point at the **same** `$TERARC_VERA_DATA` (no mix of old/new roots).
3. Do **not** mount `chroma_db/anthropic` onto `/app/chroma_db` — mount the parent `chroma_db/`.
4. Do **not** put corpus PDFs under `Catalog/` or `chroma_db/`; sources go under `resources/<Type>/<Category>/{pdf,png,doc}/`.
5. Fresh deploy: empty `chroma_db/` + empty `Catalog/` is fine — first `entrypoint` / `ingest.py` builds indexes and `catalog.sqlite`. Copying only `resources/` without Chroma/Catalog means search stays empty until ingest runs.
6. Moving data between hosts: copy the whole `terarc_vera_data/` tree together so trackers, `out/`, Chroma, and catalog stay aligned.
7. After first boot: `docker compose … exec agentic-ai python createsuperuser.py` so `Auth/auth.sqlite` exists.

**What is generated vs what you supply**

| You supply | System generates |
|------------|------------------|
| PDFs/PNG/DOCX under `resources/…/{pdf,png,doc}/` | `resources/…/out/…/extracted_text.md`, classifier JSON |
| Category folders (or Admin UI) | Ingest tracker JSON under `resources/` |
| (optional) seed users via scripts | `Auth/auth.sqlite`, `chat_rooms/…` |
| — | `Catalog/catalog.json`, `catalog.sqlite`, `.corpus_reload_stamp` |
| — | `chroma_db/anthropic/` (and openai profiles if enabled) |

### Reset and full reingest

Delete **derived** ingest artifacts only. Keep source files under `resources/…/{pdf,png,doc}/`, and (usually) `Auth/` and `chat_rooms/`.

| Path | Why remove |
|------|------------|
| `Catalog/catalog.json` | Old catalog metadata |
| `Catalog/catalog.sqlite` (+ any `catalog.sqlite-*`) | SQL catalog; rebuilt from new JSON |
| `Catalog/.corpus_reload_stamp` | Optional; safe to leave |
| `chroma_db/` contents (or the whole directory) | Vector indexes; forces full re-embed |
| `resources/**/out/` | `extracted_text.md`, `classifier.json`, extract sidecars |
| `resources/.*_embedded_files*.json` | Ingest trackers; without these, skip mode will not reprocess |

Example (host):

```bash
DATA=/path/to/terarc_vera_data

rm -f "$DATA/Catalog/catalog.json" "$DATA/Catalog/catalog.sqlite"
rm -f "$DATA/Catalog/catalog.sqlite"-*
rm -rf "$DATA/chroma_db"/*

find "$DATA/resources" -type d -name out -prune -exec rm -rf {} +
rm -f "$DATA/resources"/.*_embedded_files*.json
```

Then run ingest (or restart with `STARTUP_INGEST=true`). Fresh `classifier.json`, `catalog.json`, `catalog.sqlite`, and Chroma indexes are rebuilt.

**Keep:** `resources/<Type>/<Category>/{pdf,png,doc}/` (sources), `Auth/` (users/tokens), `chat_rooms/` (chat history, if you want it).

### Two data planes

**1. Catalog plane (SQL)** — one row per ingested document in `catalog_documents`:

- Fields: `document_id`, `title`, `year`, `source`, `venue_type`, `content_type`, `resource_type`, `category`, paths to extract sidecars.
- Built from `catalog.json` (scanner or classifier aggregation), not from Chroma.
- Powers **`sql_query`** and the **catalog list fast path** (direct SQL, no inner SQL agent).

**2. Corpus plane (vectors)** — many chunks per document in Chroma:

- Chunk metadata: `poster_id`, `source`, `content_type`, page hints, optional image URLs (legacy poster paths).
- Built from `extracted_text.md` produced under `resources/.../out/{pdf|png|doc}/<document_id>/`.
- Powers **`chroma_corpus_search`** / `asearch_posters` (semantic + keyword hybrid retrieval).

The API never runs SQL against Chroma. Listing “all ASCO papers” should hit catalog SQL; “what did the NB003 poster say about X?” hits vector search.

### Resources layout (`resources_layout.py`)

Admin-defined **category** folders sit under each **resource type** (Publication, Poster, Flyer, or custom types). Every category has the same three input folders: **`pdf/`**, **`png/`**, and **`doc/`**.

```text
resources/
  <ResourceType>/                 # Publication | Poster | Flyer | Guideline | …
    <Category>/                   # e.g. AACR-2025, journal, Internal-only
      pdf/                        # *.pdf
      png/                        # *.png, *.jpg, …
      doc/                        # *.docx (Microsoft Word)
      out/
        pdf/<document_id>/
          extracted_text.md       # kept after embed (search + catalog scanner)
          classifier.json         # one catalog row’s metadata shape
        png/<document_id>/        # same for image inputs
        doc/<document_id>/        # same for Word inputs
```

**Trackers** (under `resources/`, per resource type and media bucket — `pdf`, `png`, or `doc`; optionally suffixed per embedding profile):

- `.posters_pdf_embedded_files.json`, `.publications_doc_embedded_files.json`, `.flyers_png_embedded_files.json`, etc.
- Store file stamp + paths so bulk ingest **skips** unchanged files unless the Chroma index is missing.

After embed, bulk ingest **prunes** transient sidecars (`images/`, `figures.json`, `tables.json`, `chunk_image_index.json`) via `_prune_extraction_sidecars()` to save disk. **`ingest.py --pdf`** does the same after single-file re-extract.

**Versioned filenames** — see [Document version suffixes](#document-version-suffixes) below. When `INGEST_KEEP_LATEST_VERSION=true` (default), ingest keeps only the **newest** file per logical series in the same category. Older versions are purged from Chroma (all embedding profiles), tracker JSON, and `out/`. Source files in `pdf/` / `png/` / `doc/` are **not** deleted automatically. Re-extract/re-embed also deletes prior Chroma chunks for the same `document_id` before writing new ones.

#### Document version suffixes

Use a **trailing `_v…` tag** on the filename (before `.pdf`, `.docx`, etc.) so ingest can tell that two files are versions of the same document and keep only the latest.

**Pattern**

```text
<BaseName>_v<version>.<ext>
```

- `<BaseName>` — stable document name (e.g. `Predicine_Bioinformatics_FAQ`)
- `_v` — literal underscore + letter `v` (case-insensitive)
- `<version>` — digits, optionally with dots and a trailing letter:
  - `1`, `1.1`, `1.0.1`, `2.0`
  - optional letter suffix: `1.0b`, `1.0.1a`
- The `_v…` block must be at the **end** of the filename stem (not in the middle)

**Examples (same series — only the highest version is ingested)**

| Filename | Series name | Active when all exist |
|----------|-------------|------------------------|
| `Predicine_Bioinformatics_FAQ_v1.0b.docx` | `Predicine_Bioinformatics_FAQ` | |
| `Predicine_Bioinformatics_FAQ_v1.1.docx` | `Predicine_Bioinformatics_FAQ` | |
| `Predicine_Bioinformatics_FAQ_v1.3.docx` | `Predicine_Bioinformatics_FAQ` | **v1.3** |

Versions do **not** need to be consecutive (`v1.2` can be skipped; `v1.3` still wins over `v1.1`).

**Examples (different documents — each ingested separately)**

| Filename | Why |
|----------|-----|
| `APM-3002-01_Sample_Input_Requirements.pdf` | No `_v` suffix → not versioned |
| `FAQ_v1.1.docx` in `Internal-only/` vs `FAQ_v1.1.docx` in `journal/` | Different **category** → different series |
| `Poster_A_v1.0.pdf` vs `Poster_B_v1.0.pdf` | Different base name → different series |

**Where to put files**

```text
resources/Guideline/Internal-only/doc/Predicine_Bioinformatics_FAQ_v1.4.docx
```

After adding a newer version, restart ingest (or the container). Ingest will extract/embed **v1.4** and remove **v1.3** (and any older `_v…` siblings in that category) from Chroma, trackers, and `out/doc/`.

**Same filename, updated content** — replace the file in place (e.g. still `…_v1.3.docx`). Ingest treats it as the same document and re-extracts/re-embeds when the file changes; no version-suffix bump required.

**Disable keep-latest** (ingest every `_v…` file independently):

```bash
INGEST_KEEP_LATEST_VERSION=false
```

### Ingest pipeline (`ingest.py` → `poster_pipeline.py` → `server.py`)

```text
run_ingest  (CLI · container startup · admin POST /ingest/run)
    │
    └── FOR EACH embedding profile  (huggingface · openai-small)
            │
            ├─ scan resources/{type}/{category}/{pdf|png|doc}/
            │
            ├─ INGEST_KEEP_LATEST_VERSION=true (default)
            │     ├─ active file = newest _v… per series
            │     └─ purge superseded + orphan rows (Chroma · tracker · out/)
            │
            └─ FOR EACH active file
                    │
                    ├─ tracker + out/ OK + Chroma OK        → skip
                    ├─ tracker + out/ OK + Chroma missing   → re-chunk/embed from extracted_text.md
                    └─ new or changed source                  → extract by format:
                            Poster PDF     → OCR-first · zoom · optional AI
                            Publication PDF→ PyMuPDF · OCR if thin · optional AI
                            Flyer PDF      → raster OCR
                            PNG            → panel OCR
                            DOCX           → python-docx
                            │
                            └─► extracted_text.md
                                  → classifier.json
                                  → purge old Chroma chunks
                                  → chunk · embed → profile Chroma dir
                                  → prune sidecars · update tracker JSON
            │
            └── AFTER ALL PROFILES
                    catalog.json  ← refresh from classifier.json files
                    catalog.sqlite← rebuild
                    mark_corpus_reload  (API workers reload index)
```

**Phases in code**

1. **Discover & version policy** — `discover_all_resources()` when keep-latest is on; `partition_corpus_inputs_by_latest_grouped()` picks the active winner and queues older `_v…` siblings for `corpus_purge` (Chroma, tracker, `out/`). Admin **delete file** uses the same purge helpers for a single upload.
2. **Extract once, embed many** — HuggingFace / `EXTRACT_TRACKER_PROFILE` trackers hold extract state (`extracted_text.md`). OpenAI embedding profiles reuse that text and only maintain their own embed trackers + Chroma dirs (`chroma_db/anthropic/`, `chroma_db/openai/...`).
3. **Skip / re-embed** — If tracker + `out/` exist and Chroma still has chunks, the file is skipped. If extract exists but Chroma is missing, ingest re-chunks from disk without re-OCR. Changed file mtimes force full re-extract.
4. **Per-file index write** — Optional incremental flush (`INGEST_EMBED_FLUSH_EACH_FILE`, `INGEST_EMBED_FLUSH_CHUNKS`) embeds chunks before the profile pass finishes; trackers are committed at end of each profile.
5. **Catalog materialization** — After all profiles: `ensure_catalog_json_from_corpus()` then `ensure_catalog_database_from_json(force=True)`.

**PDF extract order (env-controlled):**

| Resource | Default path | Notes |
|----------|--------------|-------|
| **Poster (PDF and PNG)** | PDF: OCR-first (`INGEST_POSTER_PDF_OCR_FIRST=true`), raster zoom 3→4; PNG: Tesseract on the image | `INGEST_PDF_OCR_ZOOM`, `INGEST_PDF_OCR_ZOOM_MAX`, `INGEST_PDF_OCR_ZOOM_ESCALATE` apply to **Poster PDF** raster OCR (not Publication/Flyer defaults). Avoids PowerPoint bullet-glyph noise on PDFs. |
| **Publication** | Light `get_text` first | Fast for real vector PDFs |
| **Publication (scanned)** | OCR when PyMuPDF finds &lt; `INGEST_PDF_MIN_TEXT_LAYER_CHARS` (40) | `INGEST_PDF_OCR_IF_NO_TEXT_LAYER=true` |
| **Flyer** | Always page raster + Tesseract | `pdf_extract/flyer_ocr.py`; optional `FLYER_PDF_OCR_ZOOM` |
| **DOCX** (Guideline, etc.) | `python-docx` paragraph text | Written to `out/doc/<document_id>/extracted_text.md` |
| **PNG** | Tesseract panel OCR by default | `POSTER_PNG_AI_OCR=true` for OpenAI vision OCR |

Optional **`POSTER_PDF_AI_EXTRACT=true`** runs full figure/table AI pipeline (`pdf_extract/ai_pipeline.py`) — higher RAM; default off in compose.

**Single-file re-ingest:** `ingest.py --pdf <path> [--ocr-zoom N] [--extract-only] [--embedding-profile …]` deletes the doc’s `out/…` tree, re-extracts, optionally replaces Chroma rows (`INGEST_REPLACE_CHROMA_ON_REEXTRACT=true`).

**Embedding profiles** (`model_registry.py`): each profile has its own Chroma subdir and tracker suffix (e.g. `huggingface` → `chroma_db/anthropic/`, OpenAI → `chroma_db/openai/text-embedding-3-small/`). Entrypoint default `STARTUP_INGEST_PROFILES=all` builds all configured indexes once; Uvicorn workers set `STARTUP_INGEST=false` and only load existing indexes.

### Catalog metadata flow

Runs at the end of every `run_ingest()` (see pipeline above).

```text
Per document (during ingest)
    out/.../classifier.json
            │
            ├──────────────────────────┐
            ▼                          ▼
    ensure_catalog_json_from_corpus   corpus_catalog_scanner.py  (manual / refresh)
            │                          │
            └──────────┬───────────────┘
                       ▼
                 catalog.json
                       │
                       ▼
              catalog.sqlite  (catalog_sqlite.py)
                       │
                       ▼
         UnifiedDataAgent  —  sql_query tool + catalog list fast path
```

1. **Per document:** ingest writes `classifier.json` (deterministic fields + optional LLM enrichment when `INGEST_CLASSIFIER_USE_LLM=true` and `ANTHROPIC_API_KEY` is set).
2. **Aggregate:** `corpus_catalog_scanner.py` builds/refreshes `catalog.json` (LLM on `extracted_text.md` when JSON missing; `--from-classifier` when JSON exists).
3. **SQL DB:** `ingest.py` / `catalog_sqlite.py` materialize `catalog.sqlite` for LangChain `SQLDatabase`.
4. **Sidecar override:** `<stem>.meta.yaml` next to a PDF overrides title, authors, year, etc.

### How chat answers questions (`server.py` + `agent.py`)

Agentic Search uses `mode=combined`. The agent routes each message to one or more of the paths below.

**1. Catalog search (metadata)** — `catalog.sqlite`, tool `sql_query`

Answers *which documents exist* (lists, counts, filters)—not what they say inside.

- Examples: “list all ASCO 2024 posters”, “Guideline docs in Internal-only”.
- Queries `catalog_documents` (title, year, meeting, `resource_type`, `category`, …).
- Common list phrases use a **fast path**: fixed SQL in-process (`CATALOG_LIST_FAST_PATH`, default on), no inner SQL-agent loop.

**2. Semantic full-text search (corpus)** — Chroma, tool `chroma_corpus_search`

Answers *what documents say* (genes, methods, results, comparisons).

- Chunked `extracted_text.md` from ingest, searched by embedding similarity for the active **model stack**.
- Hybrid retrieval: vector similarity + keyword scan for names/IDs; optional high-recall pass.
- Tool returns evidence passages; the outer LLM writes the answer; 📚 **Sources** are appended from catalog metadata.

**3. Attachment analysis** — files on the chat message (`chat_attachments.py`)

Answers questions about **files you upload** (PDF, DOCX, `.txt`, `.md`, `.csv`, etc.).

- Server extracts text (up to **50 MB** per file, **10** files, **120k** chars total—`MAX_UPLOAD_MB`, `MAX_ATTACHMENT_CHARS_TOTAL`).
- Extracted text is injected into the prompt; it is **not** written to Chroma.
- Attachment-only questions (summarize, compare uploads) skip corpus search; other questions combine attachments with catalog or semantic search as needed.

**Also:** streaming uses SSE with keepalive pings (`SSE_KEEPALIVE_SECONDS`); identical LLM prompts are deduped via LangChain `SQLiteCache` (`.langchain_cache.db`). That cache is **cleared automatically** when the corpus changes (file delete, type/category delete, orphan purge, or ingest that processes/purges documents), so re-ingested docs are not shadowed by stale “no information” answers.

**No process restart after delete/re-ingest:** a stamp file (`.corpus_reload_stamp`) is updated on corpus change. Chat/query middleware and `POST /admin/api/ingest/reload-runtime` call `ensure_corpus_fresh()` so each uvicorn worker drops stale Chroma clients in-process (avoids `"Error finding id"`). Container reboot is not required for routine corpus updates.

### Model stacks

A **stack** binds one chat model to one **embedding profile** (vector index). Examples from `model_registry.py`:

| Stack id | Chat | Embeddings → Chroma |
|----------|------|---------------------|
| `anthropic:sonnet` (default) | Claude Sonnet 4 | HuggingFace → `chroma_db/anthropic/` |
| `anthropic:opus` / `haiku` | Claude Opus / Haiku | Same HF index |
| `openai:gpt-4o`, `gpt-5.5`, … | OpenAI models | `text-embedding-3-small` → `chroma_db/openai/text-embedding-3-small/` |

Clients pass `stack_id` (preferred) or legacy `model` + `embedding_profile`. `UnifiedDataAgent.use_stack()` swaps LLM + Chroma collection for the request.

### Core modules

| Module | Responsibility |
|--------|----------------|
| `server.py` | FastAPI routes, ingest-on-startup guard, SSE chat, `/source-file` downloads, Chroma delete-on-reextract |
| `agent.py` | `UnifiedDataAgent`: tools, retrieval, SQL, fast paths, poster/publication synthesis |
| `ingest.py` | CLI + `run_ingest()`, `reextract_one_pdf()` |
| `poster_pipeline.py` | Resources scan, OCR escalation, chunking, trackers, prune sidecars |
| `resources_layout.py` | Discover inputs, `out/` paths, tracker filenames |
| `catalog_sqlite.py` | JSON → SQLite, table docs for SQL agent |
| `corpus_catalog_scanner.py` | Build/refresh `catalog.json` |
| `model_registry.py` | Stacks, profiles, Chroma paths |
| `auth/` / `admin/` | Users, JWT, usage logging, admin API |
| `agent_middleware_guardrails.py` | Pre-model input guard (injection / policy) |
| `pdf_extract/` | AI/light extract, figures, tables, flyer OCR |

### Frontend (`agentic_ui/`)

- **Chat:** rooms, streaming progress, model stack picker, Agentic Search (`combined` mode).
- **Auth:** MSAL (Entra / B2C) + email login; `authFetch` attaches Bearer token; profile sent as `X-User-Display-Name` / `X-User-Email`.
- **i18n:** English / Korean / Simplified Chinese via `react-i18next` (`src/i18n/locales/`). Language switcher on login, chat header, and admin; preference stored in `localStorage` and sent as `locale` on chat/query so answers match the UI language. Corpus files stay as ingested.
- **Links:** answers use `/source-file?name=…` or `document_id=…`; UI linkifies `**file.pdf**` and markdown source lines.
- **Admin:** separate `/admin` app and session (`admin/admin_routes.py`).

### Security and operations

- **JWT:** `JWT_SECRET_KEY` on API only; Microsoft tokens exchanged once at `POST /auth/token/exchange`.
- **Concurrency:** `MAX_CONCURRENT_QUERIES` semaphore on `/query` and chat paths; ingest serialized with `MAX_CONCURRENT_INGEST`.
- **Usage:** per-request logging to `auth.sqlite` when auth enabled.
- **Guardrails:** `evaluate_input_guard()` runs before SQL, LangGraph, and poster search (including stream handler).

### Design choices (summary)

1. **Catalog vs vectors** — predictable lists/counts in SQLite; semantic Q&A in Chroma.
2. **Incremental ingest** — trackers + file stamps; optional full re-embed when index missing.
3. **OCR-first posters** — quality over raw PDF text layer for slides.
4. **Fast path for catalog lists** — latency and token cost control for common meeting/Predicine queries.
5. **Tool split** — `sql_query` for metadata lists; `chroma_corpus_search` for evidence; outer agent synthesizes once.
6. **Minimal on-disk extract** — keep text + classifier; drop raster PNGs after embed unless debugging.

## Authentication

### Overview

| Path | How users sign in |
|------|-------------------|
| **Work** | Microsoft Entra SSO (IT-provisioned accounts; no self-registration in the workforce tenant) |
| **External** | B2C self-sign-up and/or local email registration |

**Access groups** (superuser admin): create named groups (`/admin` → **Groups**) and assign them to users on create/edit. Membership is stored in `auth.sqlite` (`groups`, `user_groups`) and returned on user payloads as `groups` / `group_ids`.

**Corpus ACL** (search + catalog + source downloads): each group can allow additional `resource_type` values (and optionally a category) via `group_corpus_scopes`. Search merges allowlists into **one** Chroma `where` clause and one SQL `AND` — no per-group indexes. Policy:

- Superusers / `CORPUS_ACL_ENABLED=false` → unrestricted.
- **Builtin public types** → always allowed for every signed-in user. Configure with `CORPUS_BUILTIN_RESOURCE_TYPES` (comma-separated; alias `CORPUS_PUBLIC_RESOURCE_TYPES`). Default if unset: `Flyer,Poster,Publication,Document`. Names must match `resources/<Type>/` folders at deploy time.
- Users with **no** group membership → builtins only (not private custom types).
- Users in groups → builtins ∪ union of group scopes.
- Example: builtins default + a group scoped to `Other` → Flyer/Poster/Publication/Document + Other.

```bash
# agentic_ai/.env — white-label / partner deploy example
CORPUS_ACL_ENABLED=true
CORPUS_BUILTIN_RESOURCE_TYPES=Flyer,Poster,Publication,Document
```

No default “everyone” group is required for public builtins.

**Host capacity (admin dashboard):** `/admin` → Dashboard shows system RAM, data-volume disk, Chroma index size (per embedding profile), and alerts when usage is high or the index approaches RAM. Thresholds (optional in `agentic_ai/.env`):

```bash
SYSTEM_MEMORY_WARN_PERCENT=80
SYSTEM_MEMORY_CRITICAL_PERCENT=90
SYSTEM_DISK_WARN_PERCENT=80
SYSTEM_DISK_CRITICAL_PERCENT=90
CHROMA_TO_RAM_WARN_RATIO=0.5
CHROMA_TO_RAM_CRITICAL_RATIO=0.8
```

**LLM pricing / token cost estimates (Usage dashboard):** `/admin` → Usage aggregates billed `input_tokens` / `output_tokens` by model and multiplies them by per-model rates to show estimated USD. Rates are **not** set in `.env` as JSON blobs — they come from a pricing file loaded by `agentic_ai/usage/llm_pricing.py`.

**Units:** `input` and `output` are USD per **1M tokens**.

**File resolution** (first existing file wins; that file is the full rate table):

1. `LLM_PRICING_PATH` — absolute/relative path env var, if set and the file exists  
2. `agentic_ai/usage/llm_pricing.json` — optional site override (gitignored; preferred for deploys)  
3. `agentic_ai/llm_pricing.json` — legacy site override (gitignored)  
4. `agentic_ai/usage/llm_pricing.default.json` — shipped defaults committed with the repo  

```bash
# Optional: point at a deploy-specific pricing file (e.g. outside the image)
LLM_PRICING_PATH=/app/Auth/llm_pricing.json
```

**JSON shape** (keys = chat model ids, as stored on usage events / `model_registry` `chat_model`):

```json
{
  "_comment": "Keys starting with _ are ignored. Rates are USD per 1M tokens.",
  "claude-haiku-4-5-20251001": { "input": 1.0, "output": 5.0 },
  "gpt-4o-mini": { "input": 0.15, "output": 0.6 }
}
```

**Customize without editing the default file:**

```bash
cp agentic_ai/usage/llm_pricing.default.json agentic_ai/usage/llm_pricing.json
# edit llm_pricing.json, then restart the API
```

Stack ids (e.g. `anthropic:haiku`) resolve to the stack’s `chat_model` before lookup. Unknown models still count tokens but show `—` for cost. Estimates are for operator planning, not vendor invoices. Restart the API after changing the pricing file (rates are cached for the process lifetime).

After sign-in, the API issues **your** tokens (not Microsoft’s) for API calls:

- **`access`** — short-lived Bearer token (`Authorization: Bearer <access>`)
- **`refresh`** — used with `POST /auth/token/refresh` to obtain a new access token

Microsoft tokens are only used once to prove identity (`POST /auth/token/exchange`); day-to-day chat/API traffic uses the app JWTs.

### `JWT_SECRET_KEY` (required for API auth)

This is **not** from Microsoft. Generate a random secret and set it only on the **API server** (never in the React app or `VITE_*` vars).

```bash
# macOS / Linux
openssl rand -hex 32

# or
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

Add to `agentic_ai/.env`:

```bash
JWT_SECRET_KEY=<paste-generated-secret>
AUTH_ENABLED=true
JWT_ACCESS_MINUTES=60
JWT_REFRESH_DAYS=7
```

For Entra token exchange, the API also needs the same app registration IDs as the UI (set in `agentic_ai/.env` or loaded via `agentic_ui/.env_dev` in Docker Compose):

```bash
AZURE_WORK_TENANT_ID=<directory-tenant-id>
AZURE_WORK_CLIENT_ID=<spa-client-id>
# Optional B2C / external:
# AZURE_B2C_TENANT_ID=...
# AZURE_B2C_CLIENT_ID=...
# AZURE_B2C_POLICY=B2C_1_signupsignin
```

Restart the API after changing env vars:

```bash
docker compose -f docker-compose_dev.yml up -d --build agentic-ai
```

Set `AUTH_ENABLED=false` or omit `JWT_SECRET_KEY` only for legacy local dev (unauthenticated `user_id` query param).

### Auth API endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/auth/register` | External email/password registration |
| `POST` | `/auth/token/login` | Login → `{ access, refresh, user }` |
| `POST` | `/auth/token/exchange` | Exchange Entra ID token → app tokens |
| `POST` | `/auth/token/refresh` | Refresh access token |
| `POST` | `/auth/logout` | Revoke refresh token |
| `GET` | `/auth/me` | Current user (requires Bearer) |
| `GET` | `/auth/usage` | Per-user usage summary (requires Bearer) |

Protected routes (require `Authorization: Bearer <access>` when `JWT_SECRET_KEY` is set): `/query`, `/publication/search`, all `/chat-rooms/*`.

### Test with `curl` (API on `http://localhost:8001`)

Install `jq` for readable JSON (`brew install jq` on macOS).

**1. Get a Bearer (access) token — email/password**

```bash
# Register once (skip if user exists)
curl -s -X POST http://localhost:8001/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"test@example.com","password":"testpassword123","display_name":"Test User"}' | jq .

# Login
TOKEN_JSON=$(curl -s -X POST http://localhost:8001/auth/token/login \
  -H "Content-Type: application/json" \
  -d '{"email":"test@example.com","password":"testpassword123"}')

echo "$TOKEN_JSON" | jq .

export ACCESS=$(echo "$TOKEN_JSON" | jq -r '.access')
export REFRESH=$(echo "$TOKEN_JSON" | jq -r '.refresh')
export USER_ID=$(echo "$TOKEN_JSON" | jq -r '.user.id')
```

**Refresh access token**

```bash
curl -s -X POST http://localhost:8001/auth/token/refresh \
  -H "Content-Type: application/json" \
  -d "{\"refresh\":\"$REFRESH\"}" | jq .
```

**Verify token**

```bash
curl -s http://localhost:8001/auth/me \
  -H "Authorization: Bearer $ACCESS" | jq .
```

**2. Query using the Bearer token**

Simple query (no chat room):

```bash
curl -s -X POST "http://localhost:8001/query" \
  -H "Authorization: Bearer $ACCESS" \
  -H "Content-Type: application/json" \
  -d '{"question":"How many AACR 2024 posters are there?","mode":"combined"}' | jq .
```

`mode` is `"combined"` or `"publication"`.

Chat room flow:

```bash
curl -s "http://localhost:8001/chat-rooms?user_id=$USER_ID" \
  -H "Authorization: Bearer $ACCESS" | jq .

ROOM=$(curl -s -X POST "http://localhost:8001/chat-rooms?user_id=$USER_ID" \
  -H "Authorization: Bearer $ACCESS" \
  -H "Content-Type: application/json" \
  -d '{"topic":"API test"}' | jq -r '.id')

curl -s -X POST "http://localhost:8001/chat-rooms/$ROOM/messages?user_id=$USER_ID" \
  -H "Authorization: Bearer $ACCESS" \
  -H "Content-Type: application/json" \
  -d '{"question":"list all predicine-associated publication","mode":"combined"}' | jq .
```

Usage stats:

```bash
curl -s http://localhost:8001/auth/usage \
  -H "Authorization: Bearer $ACCESS" | jq .
```

**Common errors**

| Response | Likely cause |
|----------|----------------|
| `503` … `JWT_SECRET_KEY` | Secret not set on API; add to `agentic_ai/.env` and restart |
| `401` Invalid access token | Expired or wrong token — login or refresh again |
| `401` without Bearer header | Missing `Authorization: Bearer $ACCESS` |
| `503` Work Entra not configured | Set `AZURE_WORK_TENANT_ID` / `AZURE_WORK_CLIENT_ID` on the API |

### Admin (superuser dashboard)

Django-style administration for **users**, **usage** (CRUD), and **corpus ingest**. Requires `JWT_SECRET_KEY`.

| Role | Resource types & categories | Upload files | Run ingest | Users & usage |
|------|----------------------------|--------------|------------|---------------|
| **Superuser (admin)** | Create new types and categories | Yes (including after ingest) | Yes | Yes |
| **Curator** | Select existing only | Yes (additional files) | Yes | No |

**1. Create a superuser** (run inside the API container so Python deps and `auth.sqlite` match the running server):

With Docker Compose (from repo root; container must be up):

```bash
# Interactive (prompts for email + password)
docker compose -f docker-compose_dev.yml exec -it agentic-ai python createsuperuser.py

# Non-interactive (CI / scripts)
docker compose -f docker-compose_dev.yml exec -e ADMIN_PASSWORD='your-secure-password' agentic-ai \
  python createsuperuser.py --email admin@example.com --no-input
```

Or by container name:

```bash
docker exec -it terarc_vera-agentic-ai-1 python createsuperuser.py
```

The auth database is created at `/app/auth.sqlite` inside the container (same DB the API uses). Rebuild the image after code changes; superuser data is kept across restarts unless you remove the container without a volume for `auth.sqlite`.

Local host (only if you use the same venv/deps as the container):

```bash
cd agentic_ai && python createsuperuser.py
```

**1b. Create a curator** (ingest UI — browse layout, upload files, delete uploads, run ingest; cannot create/delete types or categories, set locks, purge orphans, or manage users; uploads/deletes blocked on locked types/categories):

With Docker Compose (from repo root; container must be up):

```bash
# Interactive (prompts for email + password)
docker compose -f docker-compose_dev.yml exec -it agentic-ai python createcurator.py

# Non-interactive (CI / scripts)
docker compose -f docker-compose_dev.yml exec -e CURATOR_PASSWORD='your-secure-password' agentic-ai \
  python createcurator.py --email curator@example.com --no-input
```

Or by container name:

```bash
docker exec -it terarc_vera-agentic-ai-1 python createcurator.py
```

Local host (only if you use the same venv/deps as the container):

```bash
cd agentic_ai && python createcurator.py
```

Superusers can also assign the **Curator** role when creating or editing users in the admin UI.

**2. Open the admin UI**

- Dev: [http://localhost:5173/admin](http://localhost:5173/admin) → sign in → superusers go to `/admin/dashboard`; curators see **Corpus ingest** only
- Uses a separate browser session from the main chat app (`vera.admin.*` in `sessionStorage`)

**Admin API** — Bearer token from `POST /admin/api/login` (superuser **or** curator). Send `Authorization: Bearer <access>` on subsequent requests.

| Role | Access |
|------|--------|
| **Superuser** | Full platform admin (`/admin/api/*`) + corpus ingest |
| **Curator** | Corpus ingest only (`/admin/api/ingest/*`); blocked when a resource type or category is **locked** |

Legend in tables below: **S** = superuser only · **C** = curator or superuser.

#### Platform (`/admin/api`)

| Method | Path | Role | Purpose |
|--------|------|------|---------|
| `POST` | `/admin/api/login` | — | Login → `{ access, refresh, user }` |
| `GET` | `/admin/api/me` | S | Current admin profile |
| `GET` | `/admin/api/stats` | S | Dashboard totals (users, tokens, usage) |
| `GET` / `POST` | `/admin/api/users` | S | List (`?search=`, `?limit=`, `?offset=`) / create user |
| `GET` | `/admin/api/users/{id}` | S | Get one user |
| `PATCH` / `DELETE` | `/admin/api/users/{id}` | S | Update / delete user |
| `GET` | `/admin/api/usage/dashboard` | S | Usage charts (`?range=7d`, `?user_id=`) |
| `GET` | `/admin/api/usage/summary` | S | Per-user request totals |
| `GET` | `/admin/api/usage/events` | S | List usage events (`?user_id=`, `?limit=`) |
| `POST` | `/admin/api/usage/backfill` | S | Import token usage from saved chat rooms |
| `DELETE` | `/admin/api/usage/events/{id}` | S | Delete a usage event |
| `GET` | `/admin/api/users/{id}/tokens` | S | List access & refresh tokens for a user |
| `POST` | `/admin/api/users/{id}/tokens` | S | Issue access token (`expires_in_minutes`, optional `label`) |
| `POST` | `/admin/api/users/{id}/tokens/revoke-all` | S | Revoke all tokens for user |
| `DELETE` | `/admin/api/access-tokens/{jti}` | S | Revoke access token |
| `DELETE` | `/admin/api/refresh-tokens/{id}` | S | Revoke refresh session |

#### Corpus ingest (`/admin/api/ingest`)

| Method | Path | Role | Purpose |
|--------|------|------|---------|
| `GET` | `/admin/api/ingest/layout` | C | Resource types, categories, files (`pending_ingest`, `purged` badges); superusers also see locked types/categories |
| `GET` | `/admin/api/ingest/pending-count` | C | `{ pending_ingest_count }` |
| `POST` | `/admin/api/ingest/upload` | C | Multipart upload (`resource_type`, `category`, `bucket`, `files[]`); blocked when category locked |
| `POST` | `/admin/api/ingest/run` | C | Queue ingest subprocess (`embedding_profile`: `all` \| profiles); 202 + `{ id, status }` |
| `GET` | `/admin/api/ingest/jobs/{job_id}` | C | Poll ingest job status; on `completed`, signals corpus hot-reload |
| `POST` | `/admin/api/ingest/reload-runtime` | C | Hot-reload Chroma + catalog in this worker (**no process restart**); other workers refresh on next search |
| `DELETE` | `/admin/api/ingest/files` | C | Delete one file + purge its index (Chroma, tracker, catalog, LLM cache); blocked when locked |
| `POST` | `/admin/api/ingest/resource-types` | S | Create custom resource type |
| `DELETE` | `/admin/api/ingest/resource-types` | S | Delete custom type + full corpus purge |
| `POST` | `/admin/api/ingest/categories` | S | Create category under a type |
| `DELETE` | `/admin/api/ingest/categories` | S | Delete category + purge its corpus |
| `POST` | `/admin/api/ingest/resource-types/lock` | S | Lock/unlock type (blocks curator upload/delete) |
| `POST` | `/admin/api/ingest/categories/lock` | S | Lock/unlock category |
| `POST` | `/admin/api/ingest/purge-orphans` | S | Repair stale Chroma/catalog/tracker rows + matching LLM cache |

```bash
# Superuser — list users
ADMIN_JSON=$(curl -s -X POST http://localhost:8001/admin/api/login \
  -H "Content-Type: application/json" \
  -d '{"email":"admin@example.com","password":"your-password"}')
export ADMIN_ACCESS=$(echo "$ADMIN_JSON" | jq -r '.access')

curl -s http://localhost:8001/admin/api/users \
  -H "Authorization: Bearer $ADMIN_ACCESS" | jq .

# Curator — corpus layout + run ingest
CURATOR_JSON=$(curl -s -X POST http://localhost:8001/admin/api/login \
  -H "Content-Type: application/json" \
  -d '{"email":"curator@example.com","password":"your-password"}')
export CURATOR_ACCESS=$(echo "$CURATOR_JSON" | jq -r '.access')

curl -s http://localhost:8001/admin/api/ingest/layout \
  -H "Authorization: Bearer $CURATOR_ACCESS" | jq '.pending_ingest_count'

curl -s -X POST http://localhost:8001/admin/api/ingest/run \
  -H "Authorization: Bearer $CURATOR_ACCESS" \
  -H "Content-Type: application/json" \
  -d '{"embedding_profile":"all"}' | jq .
```

## Ingestion and Startup Flow

The container entrypoint starts the API **immediately**, then runs corpus ingest in the **background** so nginx does not return 502 while a large embed is running:

1. `python ingest.py --embedding-profile <STARTUP_INGEST_PROFILES>` (background)
2. `uvicorn server:app ...` (foreground)

Logs such as `[huggingface] EMBED START`, `↳ Progress: 32/64 chunks embedded`, and `✓ Added 64 poster chunks` come from that background ingest (“poster chunks” is the historical label for corpus chunk batches). They are **not** chat traffic.

Set `STARTUP_INGEST_PROFILES=none` (or `skip`) in Compose/`agentic_ai/.env` to skip startup ingest entirely. Prefer Admin **Run ingest** when you want a controlled job.

**Uvicorn workers:** prefer `UVICORN_WORKERS=1` on hosts with ≤8 GiB RAM and no swap. With `2+`, each worker loads `all-MiniLM-L6-v2` (and Chroma); logs often show `Load pretrained SentenceTransformer` then `Child process […] died`, which restarts workers and can interrupt ingest so files stay **Pending**.

`ingest.py` performs incremental corpus ingestion. When **`RESOURCES_ROOT`** is set (default in Docker: `/app/resources`), it scans:

```text
resources/
  <ResourceType>/          # Poster, Flyer, Publication, Guideline, …
    <Category>/              # admin-defined (e.g. AACR-2025, journal)
      pdf/   *.pdf
      png/   *.png | *.jpg | …
      doc/   *.docx
```

Each processed document writes **`classifier.json`** in the **same JSON shape as one row of `catalog.json`**. After `extracted_text.md` exists, ingest uses the **same LLM enrichment as `corpus_catalog_scanner.py`** when `ANTHROPIC_API_KEY` is set (`INGEST_CLASSIFIER_USE_LLM`, default on). Aggregate rows with **`corpus_catalog_scanner.py --from-classifier`** (no extra LLM) or re-scan with default LLM to refresh nulls.

Legacy layout (no `resources/` mount) still uses:

- `_load_poster_pdfs_incrementally(...)` / `_load_poster_image_incrementally(...)` (Publications)
- `_load_flyer_*` (Flyers)

These loaders handle:

- first-time embedding when Chroma/tracker are empty
- embedding only newly added/changed publication files on later runs

`server.py` startup then loads existing Chroma and initializes retriever/QA.

### Stop background ingest (keep the API running)

Use this when logs keep looping `EMBED START` / `Added 64 poster chunks` and you want to free CPU/IO without restarting the container (uvicorn stays up).

```bash
cd terarc_vera

# Prefer compose service name when it resolves:
docker compose exec agentic-ai python -c '
import os
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
    except Exception:
        continue
    if "ingest.py" in cmd:
        os.kill(int(pid), 9)
        print("killed", pid, cmd)
'
```

If your Compose project uses a different container name, target it explicitly:

```bash
docker exec terarc_vera-agentic-ai-1 python -c '
import os
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
    except Exception:
        continue
    if "ingest.py" in cmd:
        os.kill(int(pid), 9)
        print("killed", pid, cmd)
'
```

Confirm the API is still healthy (`curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/docs` → `200`) and that embed lines stop in `docker compose logs -f agentic-ai`.

**Do not** `docker compose restart agentic-ai` just to stop embed spam — with the default `STARTUP_INGEST_PROFILES=all`, restart starts another background ingest. To disable that on the next start:

```yaml
# docker-compose.yml → agentic-ai.environment
STARTUP_INGEST_PROFILES: "none"
```

Admin-queued jobs (`POST /admin/api/ingest/run`) are separate subprocesses; stopping those is the same `ingest.py` kill, or wait for the job to finish / mark failed if the worker PID is already dead under `Catalog/.ingest_jobs/`.

### Re-ingest one PDF (OCR zoom, no duplicate Chroma rows)

Use the **`agentic-ai` service name** (not the container name, e.g. not `terarc_vera-agentic-ai-1`):

```bash
cd terarc_vera

# Extract only — rewrite out/.../extracted_text.md (no Chroma)
docker compose exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  agentic-ai \
  python ingest.py \
  --pdf Poster/ASCO-GI-2026/pdf/2026_ASCO-GI_PredicineATLAS_Incyte_mCRC.pdf \
  --ocr-zoom 4 \
  --extract-only

# Extract + embed one profile (removes prior chunks for that poster_id first)
docker compose exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  -e INGEST_REPLACE_CHROMA_ON_REEXTRACT=true \
  agentic-ai \
  python ingest.py \
  --pdf Poster/ASCO-GI-2026/pdf/2026_ASCO-GI_PredicineATLAS_Incyte_mCRC.pdf \
  --ocr-zoom 4 \
  --embedding-profile huggingface

# Publication — extract only (scanned PDF or force higher zoom)
docker compose exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  agentic-ai \
  python ingest.py \
  --pdf Publication/<category>/pdf/<document_id>.pdf \
  --ocr-zoom 4 \
  --extract-only

# Publication — extract + embed (OCR-first if no text layer, or set INGEST_PUBLICATION_PDF_OCR_FIRST=true)
docker compose exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  -e INGEST_REPLACE_CHROMA_ON_REEXTRACT=true \
  agentic-ai \
  python ingest.py \
  --pdf Publication/<category>/pdf/<document_id>.pdf \
  --ocr-zoom 4 \
  --embedding-profile huggingface

# Publication — always OCR-first (skip PyMuPDF light extract for this run)
docker compose exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  -e INGEST_PUBLICATION_PDF_OCR_FIRST=true \
  -e INGEST_REPLACE_CHROMA_ON_REEXTRACT=true \
  agentic-ai \
  python ingest.py \
  --pdf Publication/<category>/pdf/<document_id>.pdf \
  --ocr-zoom 4 \
  --embedding-profile huggingface
```

Replace `<category>` (e.g. `AACR-2025`) and `<document_id>.pdf` with your file under `terarc_vera_data/resources/Publication/`.

`--pdf` accepts a path under `resources/` (relative to `/app/resources` in Docker) or an absolute path. It deletes that document’s `out/pdf|<png>/<document_id>/` folder, re-runs OCR/extract, optionally re-embeds, and updates ingest trackers.

OCR may write temporary `images/page_*.png` files during extract; **`ingest.py --pdf` and bulk resources ingest remove `images/`, `figures.json`, and `tables.json` afterward**, leaving only `extracted_text.md` and `classifier.json` under `out/…/`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `INGEST_PDF_OCR_ZOOM` / `POSTER_PDF_ZOOM` | `3` | **Poster PDF** raster OCR start zoom (1–4); also used when Publication/Flyer paths rasterize for OCR |
| `INGEST_PDF_OCR_ZOOM_MAX` | `4` | Max zoom for Poster PDF escalation (and same raster OCR paths) |
| `INGEST_PDF_OCR_ZOOM_ESCALATE` | `true` | Retry at higher zoom when Poster PDF (or fallback) OCR text is still thin |
| `INGEST_REPLACE_CHROMA_ON_REEXTRACT` | `true` | Delete existing Chroma rows for that `poster_id` before re-embed (`ingest.py --pdf` only) |
| `INGEST_PUBLICATION_PDF_OCR_FIRST` | `false` | Force OCR-first for all **Publication** PDFs |
| `INGEST_PDF_OCR_IF_NO_TEXT_LAYER` | `true` | **Publication** (and other types): OCR-first when PyMuPDF finds almost no text (scanned PDFs) |
| `INGEST_PDF_MIN_TEXT_LAYER_CHARS` | `40` | Below this char count → treat PDF as image-only |

Dense single-slide posters (image-only PDFs) may still need **zoom 4** for small text (e.g. `PredicineATLAS`); the default start zoom is **3** because **2** is often too thin. Filenames containing `Predicine` trigger an extra zoom step if the brand is missing from OCR text.

**Publication PDFs** use a different default path than posters:

| PDF type | Default extract order |
|----------|------------------------|
| **Poster** | OCR first (`INGEST_POSTER_PDF_OCR_FIRST=true`) — avoids PowerPoint bullet-glyph noise |
| **Publication** | PyMuPDF **light** text first (fast for real vector PDFs); if empty/thin/glyph-spam → **OCR at zoom 3+** with escalation; then AI fallback |
| **Scanned publication** | With `INGEST_PDF_OCR_IF_NO_TEXT_LAYER=true` (default), almost no text layer → **OCR-first** automatically |

To OCR **all** publications like posters during bulk ingest, set `INGEST_PUBLICATION_PDF_OCR_FIRST=true` in `agentic_ai/.env` or compose `environment`.

**Avoid duplicate index rows**

- **`ingest.py --pdf`** with `INGEST_REPLACE_CHROMA_ON_REEXTRACT=true` (default) deletes prior chunks matching `poster_id` and `source` before adding new ones.
- **Full rebuild** for a profile: stop the API, remove the Chroma directory (e.g. host `terarc_vera_data/chroma_db/anthropic`), then run `python ingest.py --embedding-profile huggingface`. For a **full corpus reset** (catalog + all trackers + all `out/` + Chroma), see [Reset and full reingest](#reset-and-full-reingest).
- **Bulk ingest** skips files already in the tracker; duplicates usually come from manual re-embed without replace. To force a full re-process of one file in bulk ingest, remove its `out/...` tree and its tracker entry (e.g. `.posters_pdf_embedded_files.json` or `.publications_pdf_embedded_files.json`, key like `Publication|AACR-2025|filename.pdf`).

Equivalent with `docker-compose_dev.yml`:

```bash
docker compose -f docker-compose_dev.yml exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  agentic-ai \
  python ingest.py \
  --pdf Poster/ASCO-GI-2026/pdf/2026_ASCO-GI_PredicineATLAS_Incyte_mCRC.pdf \
  --ocr-zoom 4 \
  --embedding-profile huggingface

# Same for a publication PDF (port 8001 dev stack)
docker compose -f docker-compose_dev.yml exec \
  -e INGEST_PDF_OCR_ZOOM=4 \
  -e INGEST_REPLACE_CHROMA_ON_REEXTRACT=true \
  agentic-ai \
  python ingest.py \
  --pdf Publication/<category>/pdf/<document_id>.pdf \
  --ocr-zoom 4 \
  --embedding-profile huggingface
```

After code changes, rebuild or copy scripts into the running container:

```bash
docker compose build agentic-ai && docker compose up -d agentic-ai
# or: docker cp agentic_ai/ingest.py terarc_vera-agentic-ai-1:/app/ingest.py
```

## Catalog (`catalog.json` → `catalog.sqlite`) for SQL / Agentic Search

Agentic Search can call **`sql_query`** only when **`catalog.sqlite`** exists. The API does **not** run SQL against Chroma; it uses a small SQLite database built from **`catalog.json`**.

| File | Role |
|------|------|
| **`catalog.json`** | Source of truth you generate or edit (array of document records). |
| **`catalog.sqlite`** | Built from `catalog.json` via **`catalog_sqlite.py`** or **`ingest.py`** (container entrypoint). |

**Where files live (Docker dev):**

```text
terarc_vera_data/Catalog/     →  /app/Catalog/   (bind-mount in docker-compose_dev.yml)
  catalog.json                 # input — create or update with corpus_catalog_scanner.py
  catalog.sqlite               # output — recreated by ingest when missing or after you delete it
```

Override the directory with `CATALOG_DIR` (e.g. `CATALOG_DIR=/app/Catalog` in the container).

### Resources (counts by `resource_type`)

After `catalog.json` / `catalog.sqlite` exist, each row has `resource_type`: **Flyer**, **Poster**, or **Publication** (from the `resources/` tree). Counts are aggregated per type:

```sql
SELECT resource_type, COUNT(*) AS n
FROM catalog_documents
WHERE resource_type IS NOT NULL AND TRIM(resource_type) <> ''
GROUP BY resource_type
ORDER BY resource_type;
```

The Agentic Search sidebar shows totals and expands each type to list **category** counts (API: `GET /catalog/resources`). Per-type category breakdown:

```sql
SELECT resource_type,
       COALESCE(NULLIF(TRIM(category), ''), '(uncategorized)') AS category,
       COUNT(*) AS n
FROM catalog_documents
WHERE resource_type IS NOT NULL AND TRIM(resource_type) <> ''
GROUP BY resource_type, category
ORDER BY resource_type, n DESC, category;
```

The catalog scanner prints type totals after a run; ingest logs them when rebuilding `catalog.sqlite`.

### 1. Ingest corpus text first (recommended)

The catalog scanner reads **`extracted_text.md`** under each document’s `out/pdf|png/<document_id>/` folder (from normal ingest). Run ingest at least once so those files exist:

```bash
docker compose -f docker-compose_dev.yml up -d --build agentic-ai
# entrypoint runs ingest.py → Chroma + catalog.sqlite (if catalog.json is already present)
```

### 2. Generate `catalog.json`

From the repo, use **`python -m catalog.corpus_catalog_scanner`** (from `agentic_ai/`). It scans:

- **`resources/`** (Publication, Poster, Flyer category trees) when mounted, and
- legacy **`Publications/`** / **`Flyers/`** roots if you pass `--publications-root` / `--flyers-root`.

Each row includes `document_id`, `source_path`, `title`, `year`, authors, organizations, etc. Paths in JSON use the `/app/...` prefix for Docker (see `CORPUS_CATALOG_DATA_ROOT` / `PREDSCIQUERY_DATA_ROOT` in the script docstring).

**Docker (write into the mounted Catalog folder):**

```bash
docker compose -f docker-compose_dev.yml exec agentic-ai \
  python -m catalog.corpus_catalog_scanner -o /app/Catalog/catalog.json
```

**Automatic policy** (when `-o` points at a file): if **`catalog.json` is missing**, the scanner uses **LLM on `extracted_text.md`** (classifier.json prefill when present). If **`catalog.json` already exists**, it **collects from `classifier.json`** only (no extra Anthropic calls). Override with `--force-llm` or `--from-classifier`.

**`ingest.py`** follows the same rule: Chroma/embed first, then build or refresh `catalog.json`, then `catalog.sqlite`.

```bash
# Usually enough: ingest creates/updates catalog.json automatically
docker compose -f docker-compose_dev.yml exec agentic-ai python ingest.py

# Manual first-time catalog (no catalog.json yet) — same as ingest’s missing-catalog path
docker compose -f docker-compose_dev.yml exec agentic-ai \
  python -m catalog.corpus_catalog_scanner -o /app/Catalog/catalog.json

# Force full LLM re-scan even when catalog.json exists
docker compose -f docker-compose_dev.yml exec agentic-ai \
  python -m catalog.corpus_catalog_scanner --force-llm -o /app/Catalog/catalog.json
```

**Local (host paths), from `agentic_ai/`:**

```bash
cd agentic_ai
export ANTHROPIC_API_KEY=...   # required unless --no-llm
export CATALOG_DIR=../terarc_vera_data/Catalog
python -m catalog.corpus_catalog_scanner -o "$CATALOG_DIR/catalog.json"
```

Optional: copy a generated file from the repo root:

```bash
cp catalog.json terarc_vera_data/Catalog/catalog.json
```

**Manual fixes:** edit `catalog.json`, or add `<stem>.meta.yaml` next to a PDF and re-run the scanner (sidecar overrides LLM fields). See `python -m catalog.corpus_catalog_scanner --help`.

### 3. Build `catalog.sqlite` from `catalog.json`

You can build the SQL catalog **without** running full corpus ingest. Use **`catalog_sqlite.py`** (recommended for catalog-only updates) or let **`ingest.py`** create it when you embed Chroma.

**Standalone CLI (`catalog_sqlite.py`)** — same logic as ingest’s catalog step:

```bash
cd agentic_ai
conda activate predsciquery   # or your venv

# Defaults: $CATALOG_DIR/catalog.json → $CATALOG_DIR/catalog.sqlite
python -m catalog.catalog_sqlite

# Explicit paths (host example)
python -m catalog.catalog_sqlite \
  --json-path /Users/users/Desktop/terarc_vera_data/Catalog/catalog.json \
  --sqlite-path /Users/users/Desktop/terarc_vera_data/Catalog/catalog.sqlite \
  --overwrite
```

Short flags: `-j` / `--json-path`, `-o` / `--sqlite-path`, `-f` / `--overwrite`.

**Docker:**

```bash
docker compose -f docker-compose_dev.yml exec agentic-ai \
  python -m catalog.catalog_sqlite -j /app/Catalog/catalog.json -o /app/Catalog/catalog.sqlite -f
```

Without `--overwrite`, an existing non-empty `catalog.sqlite` is left unchanged (ingest behaves the same way).

**Via `ingest.py`** (also embeds Chroma when `ANTHROPIC_API_KEY` is set):

```bash
docker compose -f docker-compose_dev.yml exec agentic-ai python ingest.py
```

**Force rebuild (either path):**

```bash
rm -f terarc_vera_data/Catalog/catalog.sqlite terarc_vera_data/Catalog/catalog.sqlite-*
python -m catalog.catalog_sqlite -j ../terarc_vera_data/Catalog/catalog.json \
  -o ../terarc_vera_data/Catalog/catalog.sqlite --overwrite
```

**Catalog-only workflow (no `ingest.py`):**

```bash
# 1) After corpus text exists under resources/ (ingest once, or copy extracted_text.md trees)
docker compose -f docker-compose_dev.yml exec agentic-ai \
  python -m catalog.corpus_catalog_scanner -o /app/Catalog/catalog.json

# 2) JSON → SQLite
docker compose -f docker-compose_dev.yml exec agentic-ai \
  python -m catalog.catalog_sqlite -j /app/Catalog/catalog.json -o /app/Catalog/catalog.sqlite --overwrite

# 3) Start or restart API (entrypoint ingest will skip catalog if sqlite already exists)
docker compose -f docker-compose_dev.yml up -d agentic-ai
```

Check API logs for: `Catalog SQLite attached for sql_query: /app/Catalog/catalog.sqlite`. If you see `No catalog.sqlite ... combined mode will omit SQL`, confirm the file path and that the DB is non-empty.

**Note:** `catalog.sqlite` powers **SQL metadata** (`sql_query`). **Vector search** (`chroma_corpus_search`) still needs `chroma_db` from full `ingest.py` unless you already have a populated Chroma directory.

### Example SQL the agent uses

Meeting / year list (metadata only — downloads use `source_path` / `document_id` from this table):

```sql
SELECT document_id, title, year, source, venue_type, content_type, source_path
FROM catalog_documents
WHERE year = 2024 AND UPPER(category) LIKE '%AACR-2024%' AND resource_type = 'Poster'
ORDER BY (year IS NULL), year DESC, title;
```

Table docs for the model are in `agentic_ai/catalog/catalog_sqlite.py` (`CATALOG_TABLE_DOCUMENTATION`).

## Runtime Data Paths (Docker)

Durable data is the host tree documented in [Host data root (`terarc_vera_data/`)](#host-data-root-terarc_vera_data). Inside the container:

| Container path | Role |
|----------------|------|
| `/app/resources` | Corpus inputs + `out/` extracts + ingest trackers (`RESOURCES_ROOT`) |
| `/app/chroma_db` | Chroma indexes (`anthropic/`, `openai/…`) |
| `/app/Catalog` | `catalog.json`, `catalog.sqlite`, reload stamp |
| `/app/Auth` | `auth.sqlite` (`AUTH_DB_PATH`) |
| `/app/chat_rooms` | Per-user chat room JSON |
| `/app/.langchain_cache.db` | LLM response cache (under the app dir; not in `terarc_vera_data`) |

Ingest trackers live under **`/app/resources/`** (e.g. `.publications_pdf_embedded_files.json`), not under `/app/` root.

## Tracker Versioning

In `agentic_ai/poster_pipeline.py`:

- `POSTER_INDEX_VERSION = 1` (PDF pipeline)
- `POSTER_PNG_INDEX_VERSION = 1` (PNG pipeline)

Single-page PDF posters: **new** files (not yet in the PDF tracker) get a **symlink** under `Publications/out/pdf/<id>/images/<same-basename>.pdf` pointing at the file in `Publications/pdf/` (no full-page PNG). **Re-ingested** PDFs that already have a tracker entry still use the legacy full-page raster unless `POSTER_PDF_SINGLE_PAGE_RASTER=true` (always raster) or you remove them from the tracker so they count as new again. The API serves those assets with `StaticFiles(..., follow_symlink=True)` so URLs stay under `/publication-assets/...`.

PNG/JPEG poster inputs (single full image): the pipeline symlinks the source file into `Publications/out/png/<id>/images/<basename>` instead of copying or re-encoding to `page_001_img_01.png`.

**Full-page PNG vs original PDF size:** A PDF is mostly **vector** (and compressed streams). A fallback `page_*_full.png` is a **bitmap** of every pixel, so it is often **much larger on disk** than the PDF—especially at high render scale. By default the full-page fallback uses **`POSTER_PDF_FULLPAGE_ZOOM=1`** (1×); **Poster PDF** raster OCR uses **`INGEST_PDF_OCR_ZOOM`** / **`POSTER_PDF_ZOOM`** (default **`3`**). Full-page synthesised figures also record **`source_document_url`** so chunks and the publication appendix include a working **`/source-file`** link to the original PDF (re-run ingest for PDFs processed before that field existed).

**Table image crops (`page_*_tbl_*.png`):** Camelot reports bboxes in **PDF bottom-left** coordinates; PyMuPDF clips in **top-left** space. The pipeline converts Camelot bboxes before rendering (`PDF_CAMELOT_BBOX_CONVERT=false` to opt out). **`PDF_TABLE_CROP_EXPAND_CAPTION=false`** skips merging “Table N” caption text into the crop box. **Corrected proofs** (author queries, purple highlights as text, figure-legend paragraphs) are often mis-detected as tables by `find_tables`; the extractor now drops those via content/geometry heuristics before saving `page_*_tbl_*.png`. Re-ingest to refresh bad crops.

Each tracker JSON stores:

- `version`
- `categories` (optional summary counts by category folder, resources layout only)
- `files` — each key is a source path; value is either a stamp string (legacy) or an object:
  `{ "stamp", "category", "resource_type", "conference", "year", "document_id", "content_type" }`
- `files` (file path -> stamp map)

Version mismatches trigger reprocessing for that pipeline.

If a PDF/image is **already in the tracker** with a matching file stamp and the expected extract outputs exist under `Publications/out/...`, the pipeline **skips** it (no re-extract / re-embed in that run). Only **new** files (not tracked or changed stamp) are processed. To force a rebuild, remove that file’s entry from the tracker JSON or update the source file so its stamp changes.

## Scripts

- `scripts/link_png_poster_assets.sh` — For each `Publications/out/png/<id>/images/page_001_img_01.png`, replace with a **symlink** to the matching file under `Publications/png/`. Resolves names when `<id>` ends in `._2`, `._3`, etc., or when only a prefix matches. Set `PUB` if your tree is not under `agentic_ai/Publications`, e.g.  
  `PUB=/path/to/Publications ./scripts/link_png_poster_assets.sh`

## Development

### Python environment (Conda)

Use **Python 3.11** (matches `agentic_ai/Dockerfile`).

```bash
cd agentic_ai

conda create -n predsciquery python=3.11 -y
conda activate predsciquery

python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
pip install -r requirements.txt
```

macOS extras for OCR/PDF tooling:

```bash
brew install tesseract
```

Set `CATALOG_DIR` when working with the host data tree:

```bash
export CATALOG_DIR=/Users/users/Desktop/terarc_vera_data/Catalog
```

Copy or configure `agentic_ai/.env` (`ANTHROPIC_API_KEY`, `JWT_SECRET_KEY`, etc.) before running the API or scanner.

### Backend (local)

**venv** (alternative to Conda):

```bash
cd agentic_ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Run API** (after catalog/Chroma are ready as needed):

```bash
cd agentic_ai
conda activate predsciquery   # or: source .venv/bin/activate
python ingest.py              # optional: Chroma + catalog.sqlite if missing
uvicorn server:app --host 0.0.0.0 --port 8000
```

### Frontend (local)

```bash
cd agentic_ui
npm install
npm run dev
```

### Docker Compose

1. Create and point compose volumes at a host `terarc_vera_data/` tree (see [Host data root](#host-data-root-terarc_vera_data)).
2. Ensure `agentic_ai/.env` has API keys and `JWT_SECRET_KEY`.
3. Start:

**Dev** (`docker-compose_dev.yml`):

```bash
docker compose -f docker-compose_dev.yml up --build
```

The dev compose file loads `agentic_ai/.env`, maps the API to **http://localhost:8001**, and the UI to **http://localhost:5173**.

**Production** (`docker-compose.yml`):

Create the shared Docker network once (also used by nginx if you run it on the same host):

```bash
docker network create vera-net
```

Build `agentic-ai` so the container user matches your host account (avoids permission issues on bind-mounted `terarc_vera_data/`):

```bash
# Defaults are UID/GID 1000; override with your host ids
UID=$(id -u) GID=$(id -g) docker compose up --build
```

`agentic_ai/Dockerfile` accepts `UID` / `GID` build args; `docker-compose.yml` passes them through as `${UID:-1000}` / `${GID:-1000}`.

### Reverse proxy and HTTPS

An nginx container (separate compose project, e.g. `~/nginx/`) fronts both services on `vera-net`, routing `/` to `agentic-ui:5173` and `/api/` to `agentic-ai:8000`.

**Trusted SSL (Let's Encrypt) without a custom domain.** Let's Encrypt will not issue a certificate for a bare IP. On this host, nginx uses a free hostname that resolves to the public IP:

```text
https://172-179-241-251.sslip.io/     ← trusted browser lock (use this URL)
http://172.179.241.251/               ← redirects to the sslip hostname
```

Cert files live under `~/nginx/letsencrypt/live/172-179-241-251.sslip.io/`. Self-signed / local-CA files remain in `~/nginx/certs/` as a fallback for direct IP HTTPS. Renewals run via `/etc/cron.d/vera-certbot-renew` (twice daily) with deploy hook `~/nginx/renew-hook.sh`.

Add `172-179-241-251.sslip.io` to Vite `allowedHosts` and to the Entra SPA redirect URI list (`https://172-179-241-251.sslip.io`).

**HTTPS is required, not optional.** MSAL (Microsoft sign-in) uses Web Crypto, which browsers only expose in a [secure context](https://developer.mozilla.org/en-US/docs/Web/Security/Secure_Contexts) — HTTPS or `localhost`. Served over plain HTTP, `window.crypto.subtle` is `undefined` and MSAL throws `crypto_nonexistent`. The UI degrades to email/password login in that case (`msalSupported` in `agentic_ui/src/auth/msalInstance.ts`), so it still renders, but Microsoft sign-in is unavailable.

When no domain is available yet, run a **local CA** and issue a server cert from it. A bare self-signed cert must be re-trusted on every client each time it is replaced; with a CA, clients trust the CA once and server certs can be reissued freely. Chrome and Safari also reject leaf certs valid longer than **398 days**, so keep the server cert at 397.

```bash
mkdir -p ~/nginx/certs && cd ~/nginx/certs

# 1. Local CA (10 years) — this is what clients install
openssl req -x509 -nodes -newkey rsa:4096 -days 3650 -sha256 \
  -keyout ca.key -out ca.crt \
  -subj "/C=US/O=Terarc/CN=Terarc Vera Local CA" \
  -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
  -addext "keyUsage=critical,keyCertSign,cRLSign"

# 2. Server cert (397 days) signed by that CA
openssl req -nodes -newkey rsa:2048 -sha256 -keyout server.key -out server.csr \
  -subj "/C=US/O=Terarc/CN=<PUBLIC_IP>"
printf 'basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=IP:<PUBLIC_IP>,DNS:<your-domain>,DNS:localhost\n' > server.ext
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 397 -sha256 -extfile server.ext

# 3. nginx expects the chain plus the key
cat server.crt ca.crt > fullchain.pem
cp server.key privkey.pem
chmod 600 privkey.pem server.key ca.key
```

Mount `./certs:/etc/nginx/certs:ro` and publish `443:443` in the nginx compose file, then redirect port 80 to 443. The nginx config serves the CA at `/vera-ca.crt` over plain HTTP (exempt from the redirect) so clients can fetch it before they trust the site.

**Install the CA on each client** — download `http://<PUBLIC_IP>/vera-ca.crt`, then:

| Platform | Steps |
|----------|-------|
| **macOS** | Double-click the file → Keychain Access → **login** or **System** keychain → open the "Terarc Vera Local CA" entry → Trust → *When using this certificate: Always Trust*. Restart the browser. |
| **Windows** | `certutil -addstore -f "ROOT" vera-ca.crt` in an **admin** prompt (or double-click → Install Certificate → Local Machine → *Trusted Root Certification Authorities*). |
| **Linux** | `sudo cp vera-ca.crt /usr/local/share/ca-certificates/ && sudo update-ca-certificates` |
| **Firefox** | Uses its own store: Settings → Privacy & Security → Certificates → View Certificates → Authorities → Import → check *Trust this CA to identify websites*. |

Verify from the server without installing anything:

```bash
curl --cacert ~/nginx/certs/ca.crt https://<PUBLIC_IP>/api/health
```

Keep `ca.key` private — anyone holding it can issue certs your clients will trust. Replace this whole setup with a Let's Encrypt cert once DNS points at the host.

Also required for Microsoft sign-in:

- Open inbound **443** (and 80 for the redirect) in the cloud firewall / Azure NSG.
- Register the exact origin (e.g. `https://<PUBLIC_IP>` or `https://vera.terarc.com`) as an **SPA redirect URI** in the Entra app registration. `msalConfig.ts` derives the redirect URI from `window.location.origin`, so every origin users visit must be registered.

