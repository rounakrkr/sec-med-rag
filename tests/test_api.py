from fastapi.testclient import TestClient

import generator.api as api
import generator.explainer as explainer
from generator.explainer import (
    Citation,
    EvidenceSentence,
    ExplainedResponse,
    VerificationReport,
)

client = TestClient(api.app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["retrieval_mode"] in ("hybrid", "bm25_only")
    assert isinstance(data["llm_configured"], bool)
    assert isinstance(data["embedding_configured"], bool)
    assert "llm_model" in data


def test_explain_validation_error_422():
    resp = client.post("/explain", json={"query": "   "})
    assert resp.status_code == 422


def test_zero_hit_abstention_skips_llm(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(api, "retrieve_chunks", lambda query, top_k=5, rrf_k=60: ([], "bm25_only"))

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


def test_custom_chunks_and_kg_paths(monkeypatch):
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
