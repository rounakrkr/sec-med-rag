import json
import math
from types import SimpleNamespace

import pytest

import data_pipeline.chunker as chunker
import data_pipeline.cleaner as cleaner
import data_pipeline.generate_embeddings as gen_emb
import data_pipeline.metadata as metadata_mod
import data_pipeline.pubmed_fetcher as pubmed_fetcher
import data_pipeline.qwen_embedder as qwen_embedder
import knowledge_graph.graph_builder as graph_builder
import knowledge_graph.graph_retrieval as graph_retrieval
from knowledge_graph.graph_store import GraphStore


def test_chunker_strictly_respects_max_words_with_overlap():
    # Two 7-word sentences with max_words=10: overlap + next = 14 > 10, must NOT overflow
    s1 = "One two three four five six seven."
    s2 = "Alpha beta gamma delta epsilon zeta eta."
    s3 = "Short sentence here."
    abstract = f"{s1} {s2} {s3}"

    chunks = chunker.create_chunks(abstract, max_words=10)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk.split()) <= 10


def test_qwen_embedder_dynamic_env_and_retry_after_clamp(monkeypatch):
    monkeypatch.setenv("BASE_URL", "https://first.invalid/v1")
    monkeypatch.setenv("API_KEY", "key-one")
    monkeypatch.setenv("MODEL", "model-one")
    url1, headers1, model1 = qwen_embedder.get_api_configuration()
    assert url1 == "https://first.invalid/v1/embeddings"
    assert headers1["Authorization"] == "Bearer key-one"
    assert model1 == "model-one"

    # Updating env at runtime must take effect immediately
    monkeypatch.setenv("BASE_URL", "https://second.invalid/v1/")
    monkeypatch.setenv("API_KEY", "key-two")
    monkeypatch.setenv("MODEL", "model-two")
    url2, headers2, model2 = qwen_embedder.get_api_configuration()
    assert url2 == "https://second.invalid/v1/embeddings"
    assert headers2["Authorization"] == "Bearer key-two"
    assert model2 == "model-two"

    # Retry-After clamping
    assert qwen_embedder.parse_retry_after("-5", attempt=1) == 0.0
    assert qwen_embedder.parse_retry_after("9999", attempt=1) == 60.0
    assert qwen_embedder.parse_retry_after("12.5", attempt=1) == 12.5
    assert qwen_embedder.parse_retry_after("nan", attempt=2) == 2.0
    assert qwen_embedder.parse_retry_after("inf", attempt=3) == 4.0
    assert qwen_embedder.parse_retry_after("-inf", attempt=1) == 1.0


def test_generate_embeddings_validation_and_atomic_checkpoint(monkeypatch, tmp_path):
    # Bool rejection
    assert gen_emb.is_valid_embedding([True, False, 1.0]) is False
    assert gen_emb.is_valid_embedding([0.1, float("inf")]) is False
    assert gen_emb.is_valid_embedding([0.1, 0.2, 0.3], expected_dimensions=3) is True
    assert gen_emb.is_valid_embedding([0.1, 0.2], expected_dimensions=3) is False

    out_file = tmp_path / "embedded_chunks.json"
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)

    # Pre-seed 1 completed chunk (3-dim vector, proving 4096 is NOT hardcoded)
    preseeded = [
        {
            "chunk_id": "c1",
            "pmid": "1",
            "text": "First chunk",
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {"keywords": ["diabetes"]},
        }
    ]
    gen_emb.save_chunks(preseeded, output_file=out_file)
    assert out_file.exists()
    assert not list(tmp_path.glob("*.tmp"))

    input_chunks = [
        {"chunk_id": "c1", "pmid": "1", "text": "First chunk", "metadata": {"keywords": ["diabetes"]}},
        {"chunk_id": "c2", "pmid": "2", "text": "Second chunk", "metadata": {"keywords": ["glucose"]}},
    ]

    called_with = []

    def _fake_embed_texts(texts):
        called_with.append(texts)
        return [[0.4, 0.5, 0.6] for _ in texts]

    monkeypatch.setattr(gen_emb, "embed_texts", _fake_embed_texts)

    result = gen_emb.generate_embeddings(
        input_chunks,
        output_file=out_file,
        batch_size=16,
    )

    # Only pending chunk c2 should have been embedded
    assert called_with == [["Second chunk"]]
    assert [c["chunk_id"] for c in result] == ["c1", "c2"]
    assert len(result[1]["embedding"]) == 3
    assert not list(tmp_path.glob("*.tmp"))


def test_graph_store_atomic_save_validation_and_self_loop_dedup(tmp_path):
    kg_path = tmp_path / "kg.json"
    store = GraphStore(storage_path=kg_path)
    store.add_entity("E1", "diabetes", "medical_concept")
    store.add_entity("E2", "glucose", "medical_concept")
    store.add_relationship("E1", "E1", "self_related")
    store.add_relationship("E1", "E2", "co_occurs_with")

    rels = store.get_relationships("E1")
    self_loops = [r for r in rels if r["source"] == "E1" and r["target"] == "E1"]
    assert len(self_loops) == 1
    assert self_loops[0]["direction"] == "self"

    store.save()
    assert kg_path.exists()
    assert not list(tmp_path.glob("*.tmp"))

    # Reload cleanly
    reloaded = GraphStore(storage_path=kg_path)
    assert reloaded.get_stats() == {"total_entities": 2, "total_relationships": 2}

    # Malformed node without entity_id raises ValueError (not KeyError)
    bad_path = tmp_path / "bad_kg.json"
    bad_path.write_text(json.dumps({"nodes": [{"name": "missing_id"}], "edges": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="entity_id"):
        GraphStore(storage_path=bad_path)


def test_graph_retrieval_phrase_ranking_caching_and_corrupt_graceful(monkeypatch, tmp_path):
    kg_path = tmp_path / "kg_rank.json"
    store = GraphStore(storage_path=kg_path)
    # Add partial-match entity BEFORE exact phrase entity
    store.add_entity("E_PARTIAL", "physical therapy", "medical_concept")
    store.add_entity("E_PHRASE", "physical activity", "medical_concept")
    store.add_entity("E_GLUCOSE", "blood glucose", "medical_concept")
    store.add_relationship("E_PHRASE", "E_GLUCOSE", "co_occurs_with")
    store.add_relationship("E_PARTIAL", "E_GLUCOSE", "co_occurs_with")
    store.save()

    ctx = graph_retrieval.retrieve_graph_context(
        "How does physical activity improve outcomes?",
        graph_store=store,
        max_entities=1,
    )
    assert len(ctx["matched_entities"]) == 1
    assert ctx["matched_entities"][0]["name"] == "physical activity"

    # Corrupt file degrades gracefully instead of raising
    corrupt_path = tmp_path / "corrupt_kg.json"
    corrupt_path.write_text("{corrupt json", encoding="utf-8")
    graph_retrieval.clear_graph_cache()
    monkeypatch.setattr(graph_retrieval, "_DEFAULT_STORAGE_PATH", corrupt_path)

    assert graph_retrieval.retrieve_triples("physical activity") == []
    graph_retrieval.clear_graph_cache()


def test_metadata_and_cleaner_and_pubmed_guards(monkeypatch):
    kw = metadata_mod.extract_keywords(
        "Poor sleep quality and lack of regular exercise affect metabolism and type 2 diabetes."
    )
    assert "sleep" in kw
    assert "exercise" in kw
    assert "metabolism" in kw
    assert "type 2 diabetes" in kw

    cleaned, dupes, missing = cleaner.clean_papers([
        {"pmid": "1", "title": "T1", "abstract": "A1", "year": "2024"},
        {"pmid": "1", "title": "T1", "abstract": "A1", "year": "2024"},
        {"pmid": "2", "title": "", "abstract": "A2"},
    ])
    assert len(cleaned) == 1
    assert cleaned[0]["year"] == 2024
    assert dupes == 1
    assert missing == 1

    # PubMed fetcher: verify NCBI params + malformed XML guard
    monkeypatch.setenv("NCBI_EMAIL", "research@example.org")
    monkeypatch.setattr(pubmed_fetcher, "_throttle_ncbi", lambda: None)

    captured_params = {}

    def _fake_request(method, url, params=None, data=None, timeout=30):
        captured_params["params"] = params
        return SimpleNamespace(
            status_code=200,
            headers={},
            raise_for_status=lambda: None,
            json=lambda: {"esearchresult": {"idlist": ["12345"]}},
        )

    monkeypatch.setattr(pubmed_fetcher.requests, "request", _fake_request)
    ids = pubmed_fetcher.search_pubmed("diabetes")
    assert ids == ["12345"]
    assert captured_params["params"]["tool"] == "sec-med-rag"
    assert captured_params["params"]["email"] == "research@example.org"

    # Malformed XML raises ValueError cleanly
    def _bad_xml_request(method, url, params=None, data=None, timeout=30):
        return SimpleNamespace(
            status_code=200,
            headers={},
            raise_for_status=lambda: None,
            content=b"<PubmedArticleSet><unclosed>",
        )

    monkeypatch.setattr(pubmed_fetcher.requests, "request", _bad_xml_request)
    with pytest.raises(ValueError, match="malformed XML"):
        pubmed_fetcher.fetch_papers(["12345"])


def test_direct_script_execution_has_no_module_not_found():
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent

    # Importing both scripts as standalone files (with cwd=repo_root and empty PYTHONPATH)
    for rel_script in (
        "data_pipeline/generate_embeddings.py",
        "knowledge_graph/graph_builder.py",
    ):
        script_path = repo_root / rel_script
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib.util, sys; "
                    f"spec = importlib.util.spec_from_file_location('standalone_mod', r'{script_path}'); "
                    "mod = importlib.util.module_from_spec(spec); "
                    "spec.loader.exec_module(mod); "
                    "assert hasattr(mod, 'main')"
                ),
            ],
            cwd=str(script_path.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{rel_script} failed standalone load: {proc.stderr}"


def test_evaluate_isolated_sample_db_leaves_repo_clean(monkeypatch, tmp_path):
    import generator.evaluate as evaluate_mod
    import vector_db.chroma_store as chroma_store

    sentinel_dir = tmp_path / "sentinel_live_db"
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(sentinel_dir))
    chroma_store.reset_client()

    with evaluate_mod._isolated_sample_db() as iso_dir:
        assert iso_dir.exists()
        assert chroma_store.get_collection().count() == 3
        assert not sentinel_dir.exists()

    # Original env restored and temp dir cleaned up
    assert chroma_store.resolve_persist_dir() == sentinel_dir.resolve()
    assert not sentinel_dir.exists()
