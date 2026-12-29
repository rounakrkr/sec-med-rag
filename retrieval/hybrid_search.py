from vector_db.similarity_search import semantic_search
from keyword_search.bm25_search import bm25_search


def hybrid_search(
    query,
    query_embedding,
    top_k=5,
    semantic_top_k=None,
    keyword_top_k=None,
    rrf_k=60
):
    """Combine semantic and BM25 results using Reciprocal Rank Fusion."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    for name, value in (("top_k", top_k), ("rrf_k", rrf_k)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if semantic_top_k is None:
        semantic_top_k = top_k * 2
    if keyword_top_k is None:
        keyword_top_k = top_k * 2

    for name, value in (
        ("semantic_top_k", semantic_top_k),
        ("keyword_top_k", keyword_top_k)
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    semantic_results = (
        [] if query_embedding is None
        else semantic_search(query_embedding, top_k=semantic_top_k)
    )
    keyword_results = bm25_search(query, top_k=keyword_top_k)

    fused_results = {}
    retrieval_lists = [
        ("semantic", semantic_results or []),
        ("keyword", keyword_results or [])
    ]

    for source, results in retrieval_lists:
        for rank, result in enumerate(results, start=1):
            if not isinstance(result, dict):
                continue

            chunk_id = result.get("chunk_id")
            if not chunk_id:
                continue

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "retrieval_sources": []
                }

            entry = fused_results[chunk_id]
            entry["rrf_score"] += 1 / (rrf_k + rank)

            if source not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append(source)

            if source == "semantic":
                entry["distance"] = result.get("distance")
            else:
                entry["bm25_score"] = result.get("bm25_score")

    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    final_results = []
    for result in ranked_results[:top_k]:
        sources = result["retrieval_sources"]
        result["retrieval_source"] = "hybrid" if len(sources) > 1 else sources[0]
        final_results.append(result)

    return final_results
