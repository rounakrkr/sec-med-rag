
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
    """
    Combine semantic and keyword search using
    Reciprocal Rank Fusion (RRF).
    """

    # Input validation
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    if semantic_top_k is None:
        semantic_top_k = top_k * 2

    if keyword_top_k is None:
        keyword_top_k = top_k * 2

    # Run both retrieval methods
    semantic_results = semantic_search(
        query_embedding,
        top_k=semantic_top_k
    )

    keyword_results = bm25_search(
        query,
        top_k=keyword_top_k
    )

    # Store combined results
    fused_results = {}

    retrieval_lists = [
        ("semantic", semantic_results),
        ("keyword", keyword_results)
    ]

    # Apply Reciprocal Rank Fusion
    for source, results in retrieval_lists:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "retrieval_sources": []
                }

            entry = fused_results[chunk_id]

            # Add reciprocal rank score
            entry["rrf_score"] += 1 / (rrf_k + rank)

            # Preserve individual retrieval information
            if source not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append(source)

            if source == "semantic":
                entry["distance"] = result.get("distance")

            elif source == "keyword":
                entry["bm25_score"] = result.get("bm25_score")

    # Sort by combined RRF score
    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    # Prepare final output
    final_results = []

    for result in ranked_results[:top_k]:

        result["retrieval_source"] = (
            "hybrid"
            if len(result["retrieval_sources"]) > 1
            else result["retrieval_sources"][0]
        )

        final_results.append(result)

    return final_results
