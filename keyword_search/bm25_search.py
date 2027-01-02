import math
import re

from rank_bm25 import BM25Okapi

from vector_db.chroma_store import get_collection, get_collection_version

_bm25_cache: dict = {
    "key": None,
    "ids": [],
    "documents": [],
    "metadatas": [],
    "bm25": None,
}


def clear_bm25_cache() -> None:
    """Clear the cached BM25 index (useful in tests)."""
    _bm25_cache["key"] = None
    _bm25_cache["ids"] = []
    _bm25_cache["documents"] = []
    _bm25_cache["metadatas"] = []
    _bm25_cache["bm25"] = None


def tokenize(text):
    """
    Convert text into lowercase words.
    """
    return re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())


def _build_bm25_index(tokenized_documents):
    """
    Build a BM25Okapi index and apply a positive Lucene-style IDF floor for
    terms whose standard Okapi IDF is non-positive (common on tiny corpora
    such as 1-2 documents).
    """
    bm25 = BM25Okapi(tokenized_documents)
    corpus_size = len(tokenized_documents)

    if corpus_size > 0:
        doc_freq: dict[str, int] = {}
        for tokens in tokenized_documents:
            for token in set(tokens):
                doc_freq[token] = doc_freq.get(token, 0) + 1

        for term, idf_val in list(bm25.idf.items()):
            if idf_val <= 0:
                df = doc_freq.get(term, 1)
                bm25.idf[term] = math.log(
                    1.0 + (corpus_size - df + 0.5) / (df + 0.5)
                )

    return bm25


def _get_cached_index(collection):
    cache_key = (
        id(collection),
        getattr(collection, "name", None),
        get_collection_version(),
        collection.count(),
    )

    if _bm25_cache["key"] == cache_key and _bm25_cache["bm25"] is not None:
        return (
            _bm25_cache["ids"],
            _bm25_cache["documents"],
            _bm25_cache["metadatas"],
            _bm25_cache["bm25"],
        )

    data = collection.get(include=["documents", "metadatas"])
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    ids = data.get("ids") or []

    if not documents:
        clear_bm25_cache()
        _bm25_cache["key"] = cache_key
        return [], [], [], None

    tokenized_documents = [tokenize(document) for document in documents]
    bm25 = _build_bm25_index(tokenized_documents)

    _bm25_cache["key"] = cache_key
    _bm25_cache["ids"] = ids
    _bm25_cache["documents"] = documents
    _bm25_cache["metadatas"] = metadatas
    _bm25_cache["bm25"] = bm25

    return ids, documents, metadatas, bm25


def bm25_search(query, top_k=5):
    """
    Retrieve relevant medical research chunks
    using BM25 keyword ranking.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    collection = get_collection()
    ids, documents, metadatas, bm25 = _get_cached_index(collection)

    if not documents or bm25 is None:
        return []

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    retrieved_chunks = []

    for index in ranked_indices[:top_k]:
        if scores[index] <= 0:
            continue

        retrieved_chunks.append({
            "chunk_id": ids[index],
            "text": documents[index],
            "metadata": metadatas[index],
            "bm25_score": float(scores[index]),
            "retrieval_source": "keyword",
        })

    return retrieved_chunks
