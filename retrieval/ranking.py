
import math

def rank_results(retrieved_chunks, top_k=5):
    """
    Rank retrieved medical research chunks using
    their Reciprocal Rank Fusion (RRF) scores.

    Args:
        retrieved_chunks: Results from hybrid retrieval.
        top_k: Number of final chunks to return.

    Returns:
        Ranked list of unique medical research chunks.
    """

    # Validate inputs
    if not isinstance(retrieved_chunks, list):
        raise TypeError("retrieved_chunks must be a list.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not retrieved_chunks:
        return []

    unique_chunks = {}

    # Remove duplicate chunks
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

        if chunk_id not in unique_chunks:
            unique_chunks[chunk_id] = chunk.copy()

        elif score > unique_chunks[chunk_id]["rrf_score"]:
            unique_chunks[chunk_id] = chunk.copy()

    # Sort chunks by RRF score
    ranked_chunks = sorted(
        unique_chunks.values(),
        key=lambda chunk: chunk["rrf_score"],
        reverse=True
    )

    # Assign final ranking positions
    for position, chunk in enumerate(ranked_chunks, start=1):
        chunk["rank"] = position

    # Return top K relevant chunks
    return ranked_chunks[:top_k]


import math

