from fastapi.testclient import TestClient
import pytest

import generator.api as api
import generator.explainer as explainer
from generator.explainer import (
    Citation,
    EvidenceSentence,
    ExplainedResponse,
    VerificationReport,
)
from vector_db.chroma_store import reset_client

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def _clean_api_state(monkeypatch, tmp_path):
    """Isolate ChromaDB path and reset rate limits around every API test."""
    api.reset_rate_limiter()
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_isolated"))
    reset_client()
    yield
    api.reset_rate_limiter()
    reset_client()


def test_health_rejects_placeholder_and_avoids_disk_creation(monkeypatch, tmp_path):
    target_dir = tmp_path / "never_created_chroma"
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(target_dir))
    monkeypatch.setenv("LLM_API_KEY", "your_new_key_here")
    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    reset_client()

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["retrieval_mode"] == "bm25_only"
    assert data["llm_configured"] is False
    assert data["embedding_configured"] is False
    assert data["indexed_chunks"] == 0
    assert data["index_ready"] is False
    assert not target_dir.exists()


def test_health_reports_configured_when_valid_keys(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "real-test-key")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("API_KEY", "embed-test-key")
    monkeypatch.setenv("MODEL", "qwen3-embedding")

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["llm_configured"] is True
    assert data["embedding_configured"] is True
    assert data["retrieval_mode"] == "hybrid"
    assert data["llm_model"] == "openai/gpt-oss-120b"


def test_explain_validation_error_422():
    resp = client.post("/explain", json={"query": "   "})
    assert resp.status_code == 422


def test_explain_payload_bounds_enforced(monkeypatch):
    monkeypatch.setenv("ALLOW_CUSTOM_CONTEXT", "true")

    # Query too long
    resp = client.post("/explain", json={"query": "x" * (api.MAX_QUERY_LENGTH + 1)})
    assert resp.status_code == 422

    # Too many chunks
    too_many_chunks = [
        {
            "doc_id": f"PMID-{i}",
            "title": "Title",
            "text": "Valid medical text.",
        }
        for i in range(api.MAX_CHUNKS + 1)
    ]
    resp = client.post("/explain", json={"query": "diabetes", "chunks": too_many_chunks})
    assert resp.status_code == 422

    # Chunk text too long
    resp = client.post(
        "/explain",
        json={
            "query": "diabetes",
            "chunks": [
                {
                    "doc_id": "PMID-1",
                    "title": "Title",
                    "text": "a" * (api.MAX_TEXT_LENGTH + 1),
                }
            ],
        },
    )
    assert resp.status_code == 422

    # Too many KG triples
    too_many_triples = [["a", "rel", "b"] for _ in range(api.MAX_KG_TRIPLES + 1)]
    resp = client.post(
        "/explain",
        json={"query": "diabetes", "kg_triples": too_many_triples},
    )
    assert resp.status_code == 422


def test_custom_context_blocked_by_default(monkeypatch):
    monkeypatch.delenv("ALLOW_CUSTOM_CONTEXT", raising=False)

    payload = {
        "query": "How does metformin affect HbA1c?",
        "chunks": [
            {
                "doc_id": "PMID-12345",
                "title": "Metformin and Glycemic Control",
                "text": "Metformin reduces HbA1c levels in type 2 diabetes patients.",
            }
        ],
    }
    resp = client.post("/explain", json=payload)
    assert resp.status_code == 403

    kg_only_payload = {
        "query": "How does metformin affect HbA1c?",
        "kg_triples": [["Metformin", "reduces", "HbA1c"]],
    }
    resp2 = client.post("/explain", json=kg_only_payload)
    assert resp2.status_code == 403


def test_zero_hit_abstention_skips_llm(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(
        api,
        "retrieve_chunks",
        lambda query, top_k=5, rrf_k=60: ([], "bm25_only"),
    )

    def _fail_if_called():
        raise AssertionError("_get_llm_client() should not be called on zero hits")

    monkeypatch.setattr(explainer, "_get_llm_client", _fail_if_called)

    query = "Completely unrelated nonexistent topic"
    resp = client.post("/explain", json={"query": query})
    assert resp.status_code == 200

    data = resp.json()
    assert data["query"] == query
    assert data["supported"] is False
    assert data["answer"] == explainer.ABSTENTION_MESSAGE
    assert data["citations"] == []
    assert data["evidence_sentences"] == []
    assert data["reasoning_paths"] == []
    assert data["verification"]["valid_citations_only"] is True
    assert data["verification"]["has_inline_citations"] is False
    assert data["verification"]["hallucinated_citations_removed"] == []
    assert data["verification"]["exact_quote_match_rate"] == 1.0
    assert data["verification"]["retrieval_mode"] == "bm25_only"
    assert data["verification"]["structured_output_mode"] == "none"
    assert isinstance(data["verification"]["model"], str) and data["verification"]["model"]


def test_custom_chunks_and_kg_paths_when_enabled(monkeypatch):
    monkeypatch.setenv("ALLOW_CUSTOM_CONTEXT", "true")
    captured = {}

    def _fail_retrieve(*args, **kwargs):
        raise AssertionError("retrieve_chunks() should not run when custom chunks are provided")

    def _fake_generate(query, chunks, kg_triples=None, retrieval_mode="custom"):
        captured["query"] = query
        captured["chunks"] = chunks
        captured["kg_triples"] = kg_triples
        captured["retrieval_mode"] = retrieval_mode
        return ExplainedResponse(
            query=query,
            supported=True,
            answer="Metformin reduces HbA1c levels in type 2 diabetes patients [PMID-12345].",
            citations=[
                Citation(
                    doc_id="PMID-12345",
                    title="Metformin and Glycemic Control",
                    score=0.91,
                    retrieval_sources=["keyword"],
                )
            ],
            evidence_sentences=[
                EvidenceSentence(
                    doc_id="PMID-12345",
                    quote="Metformin reduces HbA1c levels in type 2 diabetes patients.",
                    verified_in_source=True,
                )
            ],
            reasoning_paths=[f"{t[0]} --[{t[1]}]--> {t[2]}" for t in (kg_triples or [])],
            verification=VerificationReport(
                valid_citations_only=True,
                has_inline_citations=True,
                hallucinated_citations_removed=[],
                exact_quote_match_rate=1.0,
                retrieval_mode=retrieval_mode,
                structured_output_mode="json_schema_strict",
                model="openai/gpt-oss-120b",
            ),
        )

    monkeypatch.setattr(api, "retrieve_chunks", _fail_retrieve)
    monkeypatch.setattr(api, "generate_explained_response", _fake_generate)

    payload = {
        "query": "How does metformin affect HbA1c?",
        "chunks": [
            {
                "doc_id": "PMID-12345",
                "title": "Metformin and Glycemic Control",
                "text": "Metformin reduces HbA1c levels in type 2 diabetes patients.",
                "score": 0.91,
                "retrieval_sources": ["keyword"],
            }
        ],
        "kg_triples": [["Metformin", "reduces", "HbA1c"]],
        "retrieval_mode": "custom",
    }

    resp = client.post("/explain", json=payload)
    assert resp.status_code == 200

    data = resp.json()
    assert captured["chunks"][0]["doc_id"] == "PMID-12345"
    assert captured["chunks"][0]["title"] == "Metformin and Glycemic Control"
    assert captured["kg_triples"] == [["Metformin", "reduces", "HbA1c"]]
    assert captured["retrieval_mode"] == "custom"

    assert data["supported"] is True
    assert data["citations"][0]["doc_id"] == "PMID-12345"
    assert data["reasoning_paths"] == ["Metformin --[reduces]--> HbA1c"]
    assert data["verification"]["retrieval_mode"] == "custom"


def test_explain_sanitizes_503_error(monkeypatch):
    def _boom(*args, **kwargs):
        raise ValueError("secret_internal_path=/private/key.pem")

    monkeypatch.setattr(api, "retrieve_chunks", _boom)

    resp = client.post("/explain", json={"query": "diabetes"})
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert "secret_internal_path" not in detail
    assert "/private/key.pem" not in detail


def test_explain_rate_limiting(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    monkeypatch.setattr(
        api,
        "retrieve_chunks",
        lambda query, top_k=5, rrf_k=60: ([], "bm25_only"),
    )

    assert client.post("/explain", json={"query": "q1"}).status_code == 200
    assert client.post("/explain", json={"query": "q2"}).status_code == 200
    third = client.post("/explain", json={"query": "q3"})
    assert third.status_code == 429
    assert "Retry-After" in third.headers
