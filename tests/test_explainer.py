import json
from types import SimpleNamespace

import pytest

import generator.explainer as explainer


SAMPLE_CHUNKS = [
    {
        "doc_id": "PMID-12345",
        "title": "Physical Activity in Type 2 Diabetes",
        "text": "Regular physical activity can improve blood glucose control in adults with type 2 diabetes.",
        "score": 0.92,
        "retrieval_sources": ["keyword"],
    }
]


def _make_fake_client(raw_content: str):
    def _create(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw_content))]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
    )


def test_abstains_when_chunks_empty_even_with_kg_triples(monkeypatch):
    def _fail_client():
        raise AssertionError("LLM client should not be called when chunks is empty")

    monkeypatch.setattr(explainer, "_get_llm_client", _fail_client)

    resp = explainer.generate_explained_response(
        query="How does exercise help diabetes?",
        chunks=[],
        kg_triples=[["exercise", "co_occurs_with", "diabetes"]],
        retrieval_mode="bm25_only",
    )
    assert resp.supported is False
    assert resp.answer == explainer.ABSTENTION_MESSAGE
    assert resp.citations == []
    assert resp.reasoning_paths == []
    assert resp.verification.structured_output_mode == "none"


def test_hallucinated_inline_citations_are_scrubbed_from_answer(monkeypatch):
    llm_payload = {
        "supported": True,
        "answer": (
            "Regular physical activity can improve blood glucose control [PMID-12345, PMID-99999]. "
            "Sample size [10000] was reported [PMID-88888]."
        ),
        "cited_doc_ids": ["PMID-12345", "PMID-99999"],
        "evidence_sentences": [
            {
                "doc_id": "PMID-12345",
                "quote": "Regular physical activity can improve blood glucose control in adults with type 2 diabetes.",
            }
        ],
    }

    monkeypatch.setattr(
        explainer,
        "_get_llm_client",
        lambda: (_make_fake_client(json.dumps(llm_payload)), "openai/gpt-oss-120b"),
    )

    resp = explainer.generate_explained_response(
        query="How does physical activity affect blood glucose?",
        chunks=SAMPLE_CHUNKS,
    )

    assert "PMID-99999" not in resp.answer
    assert "PMID-88888" not in resp.answer
    assert "[PMID-12345]" in resp.answer
    # Plain numeric bracket [10000] must NOT be treated as a hallucinated citation
    assert "[10000]" in resp.answer
    assert "10000" not in resp.verification.hallucinated_citations_removed
    assert set(resp.verification.hallucinated_citations_removed) == {
        "PMID-99999",
        "PMID-88888",
    }
    assert resp.verification.valid_citations_only is False
    assert resp.verification.has_inline_citations is True
    assert [c.doc_id for c in resp.citations] == ["PMID-12345"]


def test_quote_match_rate_includes_invalid_doc_id_and_rejects_short_quotes(monkeypatch):
    llm_payload = {
        "supported": True,
        "answer": "Physical activity can improve glucose [PMID-12345].",
        "cited_doc_ids": ["PMID-12345"],
        "evidence_sentences": [
            {
                "doc_id": "PMID-12345",
                "quote": "Regular physical activity can improve blood glucose control in adults with type 2 diabetes.",
            },
            {
                "doc_id": "PMID-99999",
                "quote": "Fabricated study quote from a nonexistent paper.",
            },
            {
                "doc_id": "PMID-12345",
                "quote": "a",
            },
        ],
    }

    monkeypatch.setattr(
        explainer,
        "_get_llm_client",
        lambda: (_make_fake_client(json.dumps(llm_payload)), "openai/gpt-oss-120b"),
    )

    resp = explainer.generate_explained_response(
        query="How does physical activity affect glucose?",
        chunks=SAMPLE_CHUNKS,
    )

    # Only 1 of 3 evidence items is valid and meets minimum length
    assert resp.verification.exact_quote_match_rate == round(1 / 3, 3)
    assert "PMID-99999" in resp.verification.hallucinated_citations_removed
    short_quote_entry = [e for e in resp.evidence_sentences if e.quote == "a"][0]
    assert short_quote_entry.verified_in_source is False


def test_malformed_llm_payload_fields_do_not_crash(monkeypatch):
    llm_payload = {
        "supported": True,
        "answer": "Regular physical activity helps [PMID-12345].",
        "cited_doc_ids": None,
        "evidence_sentences": ["not-a-dict", None, {"doc_id": None, "quote": 123}],
    }

    monkeypatch.setattr(
        explainer,
        "_get_llm_client",
        lambda: (_make_fake_client(json.dumps(llm_payload)), "llama-3.3-70b"),
    )

    resp = explainer.generate_explained_response(
        query="Does physical activity help?",
        chunks=SAMPLE_CHUNKS,
    )

    assert resp.supported is True
    assert resp.verification.structured_output_mode == "json_object"
    assert resp.verification.exact_quote_match_rate == 0.0
    assert [c.doc_id for c in resp.citations] == ["PMID-12345"]


def test_invalid_json_from_llm_raises_value_error(monkeypatch):
    monkeypatch.setattr(
        explainer,
        "_get_llm_client",
        lambda: (_make_fake_client("not valid json {{{"), "llama-3.3-70b"),
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        explainer.generate_explained_response(
            query="Does physical activity help?",
            chunks=SAMPLE_CHUNKS,
        )


def test_llm_client_is_cached_with_explicit_timeout(monkeypatch):
    explainer.reset_llm_client_cache()
    created = []

    class FakeOpenAI:
        def __init__(self, api_key, base_url, timeout):
            self.api_key = api_key
            self.base_url = base_url
            self.timeout = timeout
            created.append(self)

    monkeypatch.setattr(explainer, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("LLM_API_KEY", "test-valid-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)

    client1, model1 = explainer._get_llm_client()
    client2, model2 = explainer._get_llm_client()

    assert client1 is client2
    assert len(created) == 1
    assert client1.timeout == explainer.DEFAULT_LLM_TIMEOUT
    assert model1 == model2 == "openai/gpt-oss-120b"
    assert "qwen/qwen3.8-27b" not in explainer.STRICT_SCHEMA_MODELS

    explainer.reset_llm_client_cache()
