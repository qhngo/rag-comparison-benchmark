# RAG Comparison Benchmark

A web application that benchmarks two RAG strategies head-to-head. Upload PDFs, ask questions, and compare Vector Index vs. Knowledge Graph retrieval side-by-side with live RAGAS and DeepEval scores.

## Prerequisites

- Python 3.10+
- Node.js 18+
- One of the following LLM backends:
  - **Ollama** (local, no API key needed) — recommended for fully offline use
  - **Anthropic API key** (`ANTHROPIC_API_KEY`)
  - **OpenAI API key** (`OPENAI_API_KEY`)
- spaCy model for Knowledge Graph NER: `python -m spacy download en_core_web_trf`

---

## 1. Environment Setup

Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Required — pick one provider
# LLM_PROVIDER=anthropic
# ANTHROPIC_API_KEY=sk-ant-...

# Or use OpenAI
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...

# Or use local Ollama (current setup)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_TIMEOUT_SECONDS=600

# Embeddings — HuggingFace BERT (no API key needed; model downloads on first use)
EMBEDDING_PROVIDER=huggingface
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Generation model
LLM_MODEL=llama3.1:8b

# Vector pipeline
VECTOR_CHUNK_SIZE=512
VECTOR_CHUNK_OVERLAP=64
VECTOR_TOP_K=5

# Graph pipeline
GRAPH_USE_LLM_RELATIONS=true
GRAPH_TOP_K_EDGES=30
GRAPH_CONFIDENCE_THRESHOLD=0.6
GRAPH_MAX_NODES=50
GRAPH_PAGES_PER_BATCH=1

# Evaluation
EVAL_FRAMEWORKS=ragas,deepeval

# OCR
OCR_USE_GPU=true
OCR_MAX_WORKERS=1

# Debugging
DEBUG_LOG_CHUNKS=true
DEBUG_CHUNK_MAX_CHARS=1000
```

---

## 2. Backend

### Install dependencies

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Run the development server

```bash
uvicorn backend.main:app --reload --port 8000
```

The API is now available at `http://localhost:8000`. Swagger docs are at `http://localhost:8000/docs`.

---

## 3. Frontend

### Install dependencies

```bash
cd frontend
npm install
```

### Run the development server

```bash
npm run dev
```

The UI is now available at `http://localhost:5173`. It proxies `/api` requests to the backend on port 8000.

---

## 4. Running Both Together (Development)

Open two terminals:

**Terminal 1 — Backend**
```bash
source .venv/bin/activate   # or .venv\Scripts\Activate.ps1 on Windows
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 — Frontend**
```bash
cd frontend
npm run dev
```

Then open `http://localhost:5173` in your browser.

---

## 5. Production Build (Single Process)

Build the frontend and let the backend serve it:

```bash
cd frontend
npm run build          # outputs to frontend/dist/
cd ..
uvicorn backend.main:app --port 8000
```

Open `http://localhost:8000`. The backend automatically detects `frontend/dist/` and serves the SPA.

---

## 6. Usage

1. **Upload** — Go to the Upload tab. Drag and drop one or more PDF files **and** a JSON ground-truth Q&A file (array of `{question, ground_truth}` objects). Both pipelines ingest simultaneously. Watch the progress indicators until status shows "Ready".

2. **Knowledge Base** — Switch to the Knowledge Base tab to explore the extracted graph: entities as nodes, relationships as edges, rendered as an interactive SVG force-graph. Filter by document or click any node to inspect its type, confidence score, source pages, and connected relations.

3. **Metrics** — Switch to the Metrics tab and click **Assess Ground Truth**. Each ground-truth question is answered by both pipelines and scored by RAGAS and DeepEval. A live progress log shows elapsed time per question.
   - Click **Cancel** to stop mid-run; a **Resume** button appears to continue from the last checkpoint.
   - Partial results are shown in the score matrix as questions complete.
   - Use **Export JSON** or **Export CSV** to download the full results.

> **Tip:** If you use Ollama, set `EVAL_LLM_MODEL` to a model that reliably follows structured prompts (e.g. `llama3.2:3b` or larger). Small models like sub-4B Gemma variants tend to produce N/A scores because they don't follow RAGAS/DeepEval's output format.

---

## 7. API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/upload` | Upload PDF + ground-truth JSON (multipart); ingestion runs in background |
| `GET` | `/api/ingest-status` | Poll ingestion progress (`idle` → `ingesting` → `ready`) |
| `POST` | `/api/upload/cancel` | Cancel an in-progress ingestion with full rollback |
| `POST` | `/api/query` | Ask a question; returns answers from both pipelines |
| `POST` | `/api/metrics` | Evaluate a stored Q&A turn with RAGAS + DeepEval |
| `POST` | `/api/metrics/ground-truth` | Run all ground-truth questions and stream SSE progress; `?resume=true` continues from last checkpoint |
| `POST` | `/api/metrics/ground-truth/cancel` | Stop a running ground-truth evaluation after the current question |
| `GET` | `/api/metrics/results` | Return the persisted assessment (partial or complete) |
| `GET` | `/api/knowledge-base` | Return current graph stats (node/edge counts, top entities) |
| `GET` | `/api/export/json` | Download assessment as JSON |
| `GET` | `/api/export/csv` | Download evaluation scores as CSV |

Full interactive docs: `http://localhost:8000/docs`

---

## 8. Running API Tests

Requires the backend to be running. Uses only `bash` and `curl` — no other tools needed.

```bash
# Standard run (tests error paths and upload validation)
bash scripts/test-api.sh

# Custom base URL
bash scripts/test-api.sh http://localhost:8000

# Full integration run (requires a real PDF already indexed)
INTEGRATION=1 bash scripts/test-api.sh
```

---

## 9. Project Structure

```
.
├── backend/
│   ├── main.py               # FastAPI app factory
│   ├── config.py             # Settings from .env
│   ├── models.py             # Pydantic DTOs and domain dataclasses
│   ├── routers/
│   │   ├── upload.py         # POST /api/upload, GET /api/ingest-status
│   │   ├── query.py          # POST /api/query
│   │   └── metrics.py        # POST /api/metrics, GET /api/export/*
│   ├── ingestion/
│   │   ├── pdf_loader.py     # PDF → text pages
│   │   ├── vector_ingestor.py
│   │   └── graph_ingestor.py
│   ├── retrieval/
│   │   ├── vector_retriever.py
│   │   └── graph_retriever.py
│   ├── generation/
│   │   └── generator.py
│   ├── evaluation/
│   │   ├── ragas_evaluator.py
│   │   ├── deepeval_evaluator.py
│   │   └── evaluator.py
│   └── pipeline/
│       ├── vector_pipeline.py
│       └── graph_pipeline.py
├── frontend/
│   └── src/
│       ├── pages/            # UploadPage, QAPage, MetricsPage
│       ├── components/       # Shared UI components
│       ├── styles/tokens.css # Design token system
│       ├── types/index.ts    # TypeScript interfaces
│       └── mock/mockData.ts  # Static mock data
├── data/
│   ├── uploads/              # Uploaded PDFs (gitignored)
│   └── book/                 # Per-document-set session data (gitignored)
│       └── [title]/
│           ├── ground_truth.json     # Uploaded Q&A pairs
│           ├── processed_cases.json  # Per-question answers + scores (updated after each question)
│           └── assessment.json       # Averaged metrics + raw scores (partial or complete)
├── scripts/
│   └── test-api.sh           # cURL-based API test suite
├── requirements.txt
└── .env                      # API keys (never committed)
```

---

## 10. Configuration Reference

All settings can be set in `.env` or as environment variables. See `backend/config.py` for the full list.

**LLM**

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `anthropic` | `anthropic`, `openai`, or `ollama` |
| `LLM_MODEL` | `claude-sonnet-4-6` | Generation model ID |
| `ANTHROPIC_API_KEY` | — | Required when provider is `anthropic` |
| `OPENAI_API_KEY` | — | Required when provider is `openai` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_TIMEOUT_SECONDS` | `600` | Per-request timeout for Ollama calls |

**Embeddings**

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (no key) or `openai` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Downloaded on first use |

**Vector Pipeline**

| Variable | Default | Description |
|----------|---------|-------------|
| `VECTOR_CHUNK_SIZE` | `512` | Tokens per chunk |
| `VECTOR_CHUNK_OVERLAP` | `64` | Overlap between consecutive chunks |
| `VECTOR_TOP_K` | `5` | Chunks retrieved per query |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage directory |

**Knowledge Graph Pipeline**

| Variable | Default | Description |
|----------|---------|-------------|
| `GRAPH_BACKEND` | `networkx` | `networkx` (in-memory) or `neo4j` |
| `GRAPH_SPACY_MODEL` | `en_core_web_trf` | spaCy model for NER — run `python -m spacy download <model>` |
| `GRAPH_USE_GPU` | `true` | Enable GPU acceleration for spaCy NER |
| `GRAPH_USE_LLM_RELATIONS` | `false` | Use LLM to extract typed `(subject, predicate, object)` triples in addition to co-occurrence edges — slower but richer graph |
| `GRAPH_NLP_BATCH_SIZE` | `8` | Pages per spaCy batch |
| `GRAPH_MIN_COOCCURRENCE_COUNT` | `1` | Minimum co-occurrences for an edge to be kept |
| `GRAPH_CONFIDENCE_THRESHOLD` | `0.6` | Minimum edge confidence included during retrieval |
| `GRAPH_MAX_NODES` | `50` | Hard cap on subgraph node count per query |
| `GRAPH_TOP_K_EDGES` | `30` | Max edges serialised into context per query |
| `GRAPH_PAGES_PER_BATCH` | `1` | Pages ingested per async batch |

**Evaluation**

| Variable | Default | Description |
|----------|---------|-------------|
| `EVAL_FRAMEWORKS` | `ragas,deepeval` | Comma-separated list; set to one to skip the other |
| `EVAL_LLM_MODEL` | same as `LLM_MODEL` | Override the judge model used by RAGAS / DeepEval — use a model that reliably follows structured prompts (e.g. `llama3.2:3b`) |

**OCR**

| Variable | Default | Description |
|----------|---------|-------------|
| `OCR_USE_GPU` | `false` | Enable GPU acceleration for OCR (requires CUDA) |
| `OCR_MAX_WORKERS` | `1` | Parallel OCR workers; keep at 1 unless you have ample VRAM |

**Debugging**

| Variable | Default | Description |
|----------|---------|-------------|
| `DEBUG_LOG_CHUNKS` | `false` | Log the first `DEBUG_CHUNK_MAX_CHARS` characters of every retrieved chunk |
| `DEBUG_CHUNK_MAX_CHARS` | `1000` | Max characters logged per chunk when `DEBUG_LOG_CHUNKS` is enabled |
