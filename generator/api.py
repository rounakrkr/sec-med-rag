from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from generator.explainer import (
    ExplainedResponse,
    generate_explained_response,
    retrieve_chunks,
)
from knowledge_graph.graph_retrieval import retrieve_triples

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]


def _env_value(name: str) -> str:
    return (os.getenv(name) or "").strip()


def _get_cors_origins() -> list[str]:
    raw = _env_value("CORS_ORIGINS")
    if not raw:
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class HealthResponse(BaseModel):
    status: str
    retrieval_mode: str
    llm_configured: bool
    embedding_configured: bool
    llm_model: str | None


class ChunkInput(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    score: float = 0.0
    retrieval_sources: list[str] = Field(default_factory=list)

    @field_validator("doc_id", "title", "text")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned


class ExplainRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Medical research question.")
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    chunks: list[ChunkInput] | None = Field(
        default=None,
        description="Optional pre-retrieved normalized chunks. Omit to run retrieve_chunks().",
    )
    kg_triples: list[list[str]] | None = Field(
        default=None,
        description="Optional knowledge graph triples [subject, predicate, object].",
    )
    retrieval_mode: str | None = Field(
        default=None,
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
    embedding_configured = all(
        bool(_env_value(var)) for var in ("BASE_URL", "API_KEY", "MODEL")
    )
    return HealthResponse(
        status="ok",
        retrieval_mode="hybrid" if embedding_configured else "bm25_only",
        llm_configured=bool(_env_value("LLM_API_KEY")),
        embedding_configured=embedding_configured,
        llm_model=_env_value("LLM_MODEL") or None,
    )


@app.post("/explain", response_model=ExplainedResponse)
def explain(payload: ExplainRequest) -> ExplainedResponse:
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
    except (RuntimeError, ValueError) as exc:
        logger.warning("Configuration or runtime error in /explain: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error in /explain")
        raise HTTPException(
            status_code=502,
            detail=f"Explanation pipeline failed ({type(exc).__name__}).",
        ) from exc