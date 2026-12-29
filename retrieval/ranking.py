import math


def rank_results(retrieved_chunks, top_k=5):
    """
    Rank retrieved medical research chunks using their RRF scores.
    Returns a ranked list of unique chunks.
    """
    if not isinstance(retrieved_chunks, list):
        raise TypeError("retrieved_chunks must be a list.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    unique_chunks = {}

    for chunk in retrieved_chunks:
        if not isinstance(chunk, dict):
            continue

        chunk_id = chunk.get("chunk_id")
        if not chunk_id:
            continue

        score = chunk.get("rrf_score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        if not math.isfinite(score):
            continue

        if chunk_id not in unique_chunks or score > unique_chunks[chunk_id]["rrf_score"]:
            unique_chunks[chunk_id] = chunk.copy()

    ranked_chunks = sorted(
        unique_chunks.values(),
        key=lambda chunk: chunk["rrf_score"],
        reverse=True
    )

    for position, chunk in enumerate(ranked_chunks, start=1):
        chunk["rank"] = position

    return ranked_chunks[:top_k]
