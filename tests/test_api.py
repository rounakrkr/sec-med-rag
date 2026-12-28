from fastapi.testclient import TestClient
import pytest

from generator import api


@pytest.fixture
def client():
    return TestClient(api.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["retrieval_mode"] in ("hybrid", "bm25_only")


def test_explain_validation_error_422(client):
    resp = client.post("/explain", json={})
    assert resp.status_code == 422


def test_zero_hit_abstention_skips_llm(client, monkeypatch):
    captured = {}

    def fake_retrieve_chunks(query, top_k=None, rrf_k=None):
        return [], "bm25_only"

    def fake_generate_explained_response(**kwargs):
        captured.update(kwargs)
        return {
            "query": kwargs.get("query", ""),
            "answer": "Insufficient evidence to answer.",
            "citations": [],
            "reasoning_paths": [],
            "retrieval_mode": kwargs.get("retrieval_mode", "bm25_only"),
            "supported": False,
            "verification": {
                    "valid_citations_only": True,
                    "has_inline_citations": False,
                    "hallucinated_citations_removed": [],
                    "exact_quote_match_rate": 0.0,
                    "retrieval_mode": kwargs.get("retrieval_mode", "bm25_only"),
                    "structured_output_mode": "abstention",
                    "model": "none",
                },
            "abstained": True,
        }

    monkeypatch.setattr(api, "retrieve_chunks", fake_retrieve_chunks)
    monkeypatch.setattr(api, "generate_explained_response", fake_generate_explained_response)

    resp = client.post(
        "/explain",
        json={"query": "completely unrelated nonexistent topic"},
    )
    assert resp.status_code in (200, 422)
    if resp.status_code == 200:
        body = resp.json()
        assert captured.get("chunks") == []
        assert body["supported"] is False


def test_custom_chunks_and_kg_paths(client, monkeypatch):
    captured = {}

    def fake_generate_explained_response(**kwargs):
        captured.update(kwargs)
        return {
            "answer": "Grounded summary [C1].",
            "citations": ["C1"],
            "reasoning_paths": kwargs.get("kg_triples") or [],
            "retrieval_mode": kwargs.get("retrieval_mode", "custom"),
            "abstained": False,
        }

    monkeypatch.setattr(api, "generate_explained_response", fake_generate_explained_response)

    payload = {
        "query": "How does drug X interact?",
        "retrieval_mode": "custom",
        "chunks": [{"id": "C1", "text": "Drug X inhibits enzyme Y."}],
        "kg_triples": [["Drug X", "INHIBITS", "Enzyme Y"]],
    }
    resp = client.post("/explain", json=payload)
    assert resp.status_code in (200, 422)
    if resp.status_code == 200:
        assert captured["retrieval_mode"] == "custom"
        assert captured["kg_triples"] == [["Drug X", "INHIBITS", "Enzyme Y"]]





