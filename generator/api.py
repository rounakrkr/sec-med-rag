from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from generator.explainer import (
    ExplainedResponse,
    generate_explained_response,
    get_llm_model,
    is_embedding_configured,
    is_llm_configured,
    retrieve_chunks,
)
from knowledge_graph.graph_retrieval import retrieve_triples
from vector_db.chroma_store import get_collection, resolve_persist_dir

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]

DEFAULT_RATE_LIMIT_REQUESTS = 30
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60.0

MAX_QUERY_LENGTH = 1000
MAX_CHUNKS = 20
MAX_KG_TRIPLES = 50
MAX_DOC_ID_LENGTH = 128
MAX_TITLE_LENGTH = 300
MAX_TEXT_LENGTH = 8000
MAX_TRIPLE_PART_LENGTH = 200
MAX_RETRIEVAL_MODE_LENGTH = 64
MAX_RETRIEVAL_SOURCES = 10
MAX_RETRIEVAL_SOURCE_LENGTH = 64

_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[str, deque[float]] = {}


def _env_value(name: str) -> str:
    return (os.getenv(name) or "").strip()


def _get_cors_origins() -> list[str]:
    raw = _env_value("CORS_ORIGINS")
    if not raw:
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _allow_custom_context() -> bool:
    return _env_value("ALLOW_CUSTOM_CONTEXT").lower() in {"1", "true", "yes", "on"}


def _get_rate_limit_config() -> tuple[int, float]:
    raw_limit = _env_value("RATE_LIMIT_REQUESTS")
    raw_window = _env_value("RATE_LIMIT_WINDOW_SECONDS")

    try:
        limit = int(raw_limit) if raw_limit else DEFAULT_RATE_LIMIT_REQUESTS
    except ValueError:
        limit = DEFAULT_RATE_LIMIT_REQUESTS

    try:
        window = (
            float(raw_window)
            if raw_window
            else DEFAULT_RATE_LIMIT_WINDOW_SECONDS
        )
    except ValueError:
        window = DEFAULT_RATE_LIMIT_WINDOW_SECONDS

    return max(1, limit), max(1.0, window)


def reset_rate_limiter() -> None:
    """Clear in-memory rate limit buckets (useful in tests)."""
    with _rate_limit_lock:
        _rate_limit_buckets.clear()


def _enforce_rate_limit(client_ip: str) -> None:
    limit, window = _get_rate_limit_config()
    now = time.monotonic()
    cutoff = now - window

    with _rate_limit_lock:
        bucket = _rate_limit_buckets.setdefault(client_ip, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= limit:
            retry_after = max(1, int(window - (now - bucket[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please retry later.",
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)


def _get_indexed_chunk_count() -> int:
    """
    Inspect indexed chunk count without creating a new ChromaDB directory
    on disk if none exists yet.
    """
    persist_dir = resolve_persist_dir()
    if not persist_dir.exists():
        return 0
    try:
        return int(get_collection(persist_dir=persist_dir).count())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unable to query ChromaDB count in /health: %s", exc)
        return 0


class HealthResponse(BaseModel):
    status: str
    retrieval_mode: str
    llm_configured: bool
    embedding_configured: bool
    llm_model: str | None
    indexed_chunks: int
    index_ready: bool


class ChunkInput(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=MAX_DOC_ID_LENGTH)
    title: str = Field(..., min_length=1, max_length=MAX_TITLE_LENGTH)
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    score: float = 0.0
    retrieval_sources: list[str] = Field(
        default_factory=list,
        max_length=MAX_RETRIEVAL_SOURCES,
    )

    @field_validator("doc_id", "title", "text")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned

    @field_validator("retrieval_sources")
    @classmethod
    def _validate_retrieval_sources(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            part = item.strip()
            if not part:
                raise ValueError("retrieval_sources items must not be blank")
            if len(part) > MAX_RETRIEVAL_SOURCE_LENGTH:
                raise ValueError(
                    f"retrieval_sources item exceeds {MAX_RETRIEVAL_SOURCE_LENGTH} characters"
                )
            cleaned.append(part)
        return cleaned


class ExplainRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description="Medical research question.",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    chunks: list[ChunkInput] | None = Field(
        default=None,
        max_length=MAX_CHUNKS,
        description="Optional pre-retrieved normalized chunks (requires ALLOW_CUSTOM_CONTEXT=true).",
    )
    kg_triples: list[list[str]] | None = Field(
        default=None,
        max_length=MAX_KG_TRIPLES,
        description="Optional knowledge graph triples [subject, predicate, object] (requires ALLOW_CUSTOM_CONTEXT=true).",
    )
    retrieval_mode: str | None = Field(
        default=None,
        max_length=MAX_RETRIEVAL_MODE_LENGTH,
        description="Optional label used when passing custom chunks (defaults to 'custom').",
    )

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned

    @field_validator("kg_triples")
    @classmethod
    def _validate_triples(
        cls, value: list[list[str]] | None
    ) -> list[list[str]] | None:
        if value is None:
            return None
        cleaned_triples: list[list[str]] = []
        for triple in value:
            if len(triple) != 3:
                raise ValueError(
                    "each kg_triple must contain exactly 3 items: [subject, predicate, object]"
                )
            parts = [part.strip() for part in triple]
            if not all(parts):
                raise ValueError("kg_triple elements must not be blank")
            if any(len(part) > MAX_TRIPLE_PART_LENGTH for part in parts):
                raise ValueError(
                    f"kg_triple elements must not exceed {MAX_TRIPLE_PART_LENGTH} characters"
                )
            cleaned_triples.append(parts)
        return cleaned_triples

    @field_validator("retrieval_mode")
    @classmethod
    def _strip_retrieval_mode(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


app = FastAPI(
    title="sec-med-rag Explainer API",
    version="0.1.0",
    description="Grounded medical RAG generation and citation verification service.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    embedding_ready = is_embedding_configured()
    llm_ready = is_llm_configured()
    indexed_chunks = _get_indexed_chunk_count()
    return HealthResponse(
        status="ok",
        retrieval_mode="hybrid" if embedding_ready else "bm25_only",
        llm_configured=llm_ready,
        embedding_configured=embedding_ready,
        llm_model=get_llm_model() if llm_ready or _env_value("LLM_MODEL") else None,
        indexed_chunks=indexed_chunks,
        index_ready=indexed_chunks > 0,
    )


@app.post("/explain", response_model=ExplainedResponse)
def explain(payload: ExplainRequest, request: Request) -> ExplainedResponse:
    client_ip = request.client.host if request.client else "unknown"
    _enforce_rate_limit(client_ip)

    if (payload.chunks is not None or payload.kg_triples is not None) and not _allow_custom_context():
        raise HTTPException(
            status_code=403,
            detail=(
                "Caller-supplied chunks and kg_triples are disabled. "
                "Set ALLOW_CUSTOM_CONTEXT=true to enable custom context overrides."
            ),
        )

    try:
        kg_triples = payload.kg_triples
        if payload.chunks is None:
            chunks, active_mode = retrieve_chunks(
                payload.query,
                top_k=payload.top_k,
                rrf_k=payload.rrf_k,
            )
            if chunks and kg_triples is None:
                kg_triples = retrieve_triples(payload.query)
        else:
            chunks = [chunk.model_dump() for chunk in payload.chunks]
            active_mode = payload.retrieval_mode or "custom"

        return generate_explained_response(
            query=payload.query,
            chunks=chunks,
            kg_triples=kg_triples,
            retrieval_mode=active_mode,
        )
    except HTTPException:
        raise
    except (RuntimeError, ValueError) as exc:
        logger.warning("Configuration or runtime error in /explain: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Explanation service is unavailable due to a configuration or runtime error.",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error in /explain")
        raise HTTPException(
            status_code=502,
            detail="Explanation pipeline failed due to an upstream error.",
        ) from exc
