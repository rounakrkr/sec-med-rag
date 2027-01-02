# sec-med-rag

Explainable Medical Literature Retrieval and Grounded Generation using Hybrid Search (Dense Embeddings + BM25 RRF), a Lightweight Concept Knowledge Graph, and Citation-Verified Structured Outputs.

## Architecture

```text
PubMed E-utilities -> Cleaner -> Sentence Chunker -> Metadata Extractor -> Embedding Runner
                                                                                |
                                                                                v
User Query ---> Hybrid Retrieval (ChromaDB Cosine + Cached BM25 + RRF) <--- ChromaDB
           |
           +--> Concept Co-occurrence Knowledge Graph (NetworkX JSON)
           |
           v
    Grounded Explainer (Strict JSON Schema / JSON Object + Abstention Guard)
           |
           +--> Inline Citation Scrubbing & Exact Verbatim Quote Verification
           v
    FastAPI Service (/health, /explain with bounds, rate limiting, CORS)
```

### Key Capabilities
- **Hybrid Retrieval with Graceful Fallback:** Combines ChromaDB cosine similarity (OpenAI-compatible / Qwen3 embeddings) and cached BM25 keyword search via Reciprocal Rank Fusion (RRF). Automatically falls back to BM25-only retrieval when embedding credentials are unset or unavailable.
- **Knowledge Graph Context:** Builds a deterministic medical concept co-occurrence graph (`knowledge_graph/graph_builder.py`) and ranks full-phrase entity matches above partial overlaps (`knowledge_graph/graph_retrieval.py`).
- **Grounded Generation & Verification:** Produces structured JSON responses with inline citations, verbatim source quotes, and a `VerificationReport` (`generator/explainer.py`). Scrubs hallucinated inline citations from the final answer, enforces minimum verbatim quote length, and abstains without calling the LLM when no supporting chunks are retrieved.
- **Hardened FastAPI Endpoint:** Bounds all request payload sizes, disables caller-supplied custom `chunks`/`kg_triples` overrides by default (`ALLOW_CUSTOM_CONTEXT=false`), enforces per-IP rate limiting, and sanitizes upstream error responses (`generator/api.py`).

## Requirements

- **Python 3.10+** (uses PEP 604 `X | Y` union type annotations)

## Quick Start

### 1. Clone and create a virtual environment

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

- Set `LLM_API_KEY` (and optionally `LLM_BASE_URL` / `LLM_MODEL`, defaulting to Groq `https://api.groq.com/openai/v1` and `openai/gpt-oss-120b`) for grounded generation.
- `BASE_URL`, `API_KEY`, and `MODEL` are optional; if omitted, retrieval runs in `bm25_only` mode.
- `CHROMA_PERSIST_DIR` defaults to `chroma_sample`.

### 3. Ingest sample literature and build the knowledge graph

```bash
python main.py
```

`main.py` ingests `data/processed/embedded_chunks.json` if present, otherwise falls back to `data/sample_chunks.json`. By default it resets the target ChromaDB collection before ingesting to keep the vector store and knowledge graph synchronized. Pass `--data <path>`, `--persist-dir <dir>`, or `--keep-existing` to customize.

### 4. Start the API server

```bash
uvicorn generator.api:app --reload
```

#### Check service health

```bash
curl http://127.0.0.1:8000/health
```

#### Query `/explain`

```bash
curl -X POST http://127.0.0.1:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"query": "How does physical activity affect blood glucose control in type 2 diabetes?", "top_k": 5}'
```

> **Security Note:** Passing custom `chunks` or `kg_triples` to `POST /explain` returns `403 Forbidden` unless `ALLOW_CUSTOM_CONTEXT=true` is explicitly configured in the environment.

#### Run the CLI directly

```bash
python -m generator.explainer "How does physical activity affect blood glucose control in type 2 diabetes?"
```

## Full PubMed Data Pipeline

Run the data ingestion pipeline modules from the repository root using `python -m` (direct script invocation is also supported):

```bash
# 1. Fetch abstracts from NCBI PubMed (set NCBI_EMAIL / NCBI_API_KEY in .env)
python -m data_pipeline.pubmed_fetcher

# 2. Deduplicate and normalize raw papers
python -m data_pipeline.cleaner

# 3. Split abstracts into sentence-aware overlapping chunks
python -m data_pipeline.chunker

# 4. Extract biomedical concept metadata
python -m data_pipeline.metadata

# 5. Generate embeddings with atomic checkpointing & resume support
python -m data_pipeline.generate_embeddings

# 6. Build the persistent concept knowledge graph
python -m knowledge_graph.graph_builder

# 7. Ingest embeddings into ChromaDB and sync the knowledge graph
CHROMA_PERSIST_DIR=chroma_data python main.py
```

## Testing & Evaluation

### Offline Unit & API Tests

The test suite runs completely offline using temporary directories and mocked clients (no external API keys or disk artifacts inside the repo required):

```bash
pytest -v
```

### Guardrail Evaluation Suite

Runs end-to-end grounding, hedging, citation, and abstention checks against an isolated temporary ChromaDB populated with `data/sample_chunks.json` (requires `LLM_API_KEY`):

```bash
python -m generator.evaluate
# Optional: save full JSON report
python -m generator.evaluate --out eval_results.json
# Optional: evaluate against your active CHROMA_PERSIST_DIR instead of the isolated sample DB
python -m generator.evaluate --use-live-db
```

## Project Structure

```text
sec-med-rag/
├── data/
│   └── sample_chunks.json          # Sample fixture for quick local setup & evaluation
├── data_pipeline/
│   ├── pubmed_fetcher.py           # Rate-limited NCBI E-utilities fetcher with retries
│   ├── cleaner.py                  # Deduplication and text normalization
│   ├── chunker.py                  # Sentence-aware chunking with bounded overlap
│   ├── metadata.py                 # Biomedical keyword & metadata enrichment
│   ├── qwen_embedder.py            # OpenAI-compatible embedding client with backoff
│   └── generate_embeddings.py      # Resumable batch embedder with atomic checkpoints
├── vector_db/
│   ├── chroma_store.py             # Lazy ChromaDB client & collection lifecycle helpers
│   ├── ingestion.py                # Validated batch vector ingestion
│   └── similarity_search.py        # Cosine vector search adapter
├── keyword_search/
│   └── bm25_search.py              # Cached BM25 search with tiny-corpus IDF handling
├── retrieval/
│   └── hybrid_search.py            # Reciprocal Rank Fusion (semantic + BM25)
├── knowledge_graph/
│   ├── graph_store.py              # Atomic NetworkX JSON graph persistence
│   ├── graph_builder.py            # Deterministic concept co-occurrence graph builder
│   └── graph_retrieval.py          # Phrase-ranked entity lookup with mtime caching
├── generator/
│   ├── explainer.py                # Structured LLM generation, scrubbing & verification
│   ├── api.py                      # FastAPI service (/health, /explain)
│   └── evaluate.py                 # Isolated guardrail evaluation harness
├── tests/                          # Offline pytest test suite
├── main.py                         # Vector DB + Knowledge Graph ingestion entrypoint
├── requirements.txt
└── .env.example
```
