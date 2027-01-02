import json
from pathlib import Path

import pytest

import keyword_search.bm25_search as bm25_mod
import main as main_mod
import retrieval.hybrid_search as hybrid_mod
import vector_db.chroma_store as chroma_store
from vector_db.ingestion import ingest_chunks


@pytest.fixture(autouse=True)
def _isolated_chroma(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_test"))
    chroma_store.reset_client()
    bm25_mod.clear_bm25_cache()
    yield
    chroma_store.reset_client()
    bm25_mod.clear_bm25_cache()


def test_chroma_store_is_lazy_and_ignores_embedded_chunks_auto_switch(monkeypatch, tmp_path):
    target_dir = tmp_path / "lazy_chroma"
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(target_dir))
    chroma_store.reset_client()

    # Merely resolving path must not create directory on disk
    resolved = chroma_store.resolve_persist_dir()
    assert resolved == target_dir.resolve()
    assert not target_dir.exists()

    # Unsetting CHROMA_PERSIST_DIR resolves explicitly to DEFAULT_PERSIST_DIR
    monkeypatch.delenv("CHROMA_PERSIST_DIR", raising=False)
    assert chroma_store.resolve_persist_dir() == chroma_store.DEFAULT_PERSIST_DIR.resolve()

    # Opening collection with explicit persist_dir initializes only that directory
    collection = chroma_store.get_collection(persist_dir=target_dir)
    assert target_dir.exists()
    assert collection.count() == 0


def test_ingestion_validation_rejects_bad_records():
    # Bool inside embedding must fail
    with pytest.raises(ValueError, match="non-numeric"):
        ingest_chunks([
            {
                "chunk_id": "c1",
                "pmid": "1",
                "text": "Diabetes text",
                "embedding": [0.1, True, 0.3],
            }
        ])

    # Non-finite value must fail
    with pytest.raises(ValueError, match="invalid number"):
        ingest_chunks([
            {
                "chunk_id": "c2",
                "pmid": "2",
                "text": "Diabetes text",
                "embedding": [0.1, float("nan"), 0.3],
            }
        ])

    # Dimension mismatch must fail
    with pytest.raises(ValueError, match="dimension mismatch"):
        ingest_chunks([
            {"chunk_id": "c1", "pmid": "1", "text": "Text one", "embedding": [0.1, 0.2]},
            {"chunk_id": "c2", "pmid": "2", "text": "Text two", "embedding": [0.1, 0.2, 0.3]},
        ])

    # Duplicate IDs must fail
    with pytest.raises(ValueError, match="Duplicate chunk IDs"):
        ingest_chunks([
            {"chunk_id": "dup", "pmid": "1", "text": "Text one", "embedding": [0.1, 0.2]},
            {"chunk_id": "dup", "pmid": "1", "text": "Text two", "embedding": [0.2, 0.3]},
        ])


def test_main_reingestion_reconciles_stale_records_and_dimensions(tmp_path):
    db_dir = tmp_path / "reingest_db"
    graph_file = tmp_path / "kg.json"

    batch1 = [
        {
            "chunk_id": "old_chunk_1",
            "pmid": "111",
            "text": "Old record about diabetes.",
            "embedding": [0.1, 0.2, 0.3, 0.4],
            "metadata": {"keywords": ["diabetes"]},
        },
        {
            "chunk_id": "old_chunk_2",
            "pmid": "112",
            "text": "Another old record.",
            "embedding": [0.5, 0.6, 0.7, 0.8],
            "metadata": {"keywords": ["glucose"]},
        },
    ]
    batch2 = [
        {
            "chunk_id": "new_chunk_1",
            "pmid": "222",
            "text": "New higher-dim record about metformin.",
            "embedding": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "metadata": {"keywords": ["metformin", "diabetes"]},
        }
    ]

    p1 = tmp_path / "batch1.json"
    p2 = tmp_path / "batch2.json"
    p1.write_text(json.dumps(batch1), encoding="utf-8")
    p2.write_text(json.dumps(batch2), encoding="utf-8")

    s1 = main_mod.run_ingestion(data_path=p1, persist_dir=db_dir, graph_path=graph_file)
    assert s1["total_records"] == 2

    # Full re-ingestion with different dimension and fewer chunks must clear stale records
    s2 = main_mod.run_ingestion(data_path=p2, persist_dir=db_dir, graph_path=graph_file)
    assert s2["total_records"] == 1
    stored_ids = chroma_store.get_collection(persist_dir=db_dir).get()["ids"]
    assert stored_ids == ["new_chunk_1"]


def test_bm25_tiny_corpus_and_index_caching(monkeypatch):
    # Single-document corpus: standard BM25Okapi would produce non-positive IDF
    ingest_chunks([
        {
            "chunk_id": "single_1",
            "pmid": "9001",
            "text": "Metformin lowers HbA1c in adults with type 2 diabetes.",
            "embedding": [0.1, 0.2, 0.3, 0.4],
            "metadata": {"section": "Abstract"},
        }
    ])

    hits = bm25_mod.bm25_search("metformin hba1c", top_k=5)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "single_1"
    assert hits[0]["bm25_score"] > 0

    # Non-matching query must still return 0 results
    assert bm25_mod.bm25_search("unrelated chemotherapy radiation", top_k=5) == []

    # Verify cache avoids re-calling collection.get() on repeated queries
    collection = chroma_store.get_collection()
    call_count = 0
    original_get = collection.get

    def _counting_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_get(*args, **kwargs)

    monkeypatch.setattr(collection, "get", _counting_get)

    bm25_mod.bm25_search("diabetes", top_k=5)
    bm25_mod.bm25_search("metformin", top_k=5)
    assert call_count == 0

    # Adding a new chunk bumps collection version and invalidates cache
    ingest_chunks([
        {
            "chunk_id": "single_2",
            "pmid": "9002",
            "text": "Regular exercise improves insulin sensitivity.",
            "embedding": [0.4, 0.3, 0.2, 0.1],
            "metadata": {"section": "Abstract"},
        }
    ])
    hits2 = bm25_mod.bm25_search("insulin sensitivity", top_k=5)
    assert [h["chunk_id"] for h in hits2] == ["single_2"]


def test_hybrid_search_rrf_fusion(monkeypatch):
    monkeypatch.setattr(
        hybrid_mod,
        "semantic_search",
        lambda emb, top_k=10: [
            {"chunk_id": "c_both", "text": "Both", "metadata": {}, "distance": 0.1},
            {"chunk_id": "c_sem", "text": "Sem", "metadata": {}, "distance": 0.2},
        ],
    )
    monkeypatch.setattr(
        hybrid_mod,
        "bm25_search",
        lambda q, top_k=10: [
            {"chunk_id": "c_kw", "text": "Kw", "metadata": {}, "bm25_score": 5.0},
            {"chunk_id": "c_both", "text": "Both", "metadata": {}, "bm25_score": 4.0},
        ],
    )

    fused = hybrid_mod.hybrid_search("diabetes", [0.1, 0.2], top_k=3, rrf_k=60)
    assert fused[0]["chunk_id"] == "c_both"
    assert fused[0]["retrieval_source"] == "hybrid"
    assert set(fused[0]["retrieval_sources"]) == {"semantic", "keyword"}
