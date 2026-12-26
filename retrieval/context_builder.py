
def build_context(ranked_chunks, query=None, max_chars=12000):
    """
    Prepare ranked medical research chunks
    for the final answer generation module.

    Args:
        ranked_chunks: Results from ranking module.
        query: Original user query.
        max_chars: Maximum context character budget.

    Returns:
        Structured context containing research text and sources.
    """

    if not isinstance(ranked_chunks, list):
        raise TypeError("ranked_chunks must be a list.")

    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    if query is not None and not isinstance(query, str):
        raise TypeError("query must be a string or None.")

    context_parts = []
    sources = []
    total_chars = 0

    for chunk in ranked_chunks:

        if not isinstance(chunk, dict):
            continue

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")

        if not chunk_id or not isinstance(text, str) or not text.strip():
            continue

        metadata = chunk.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        rank = chunk.get("rank", len(sources) + 1)

        remaining = max_chars - total_chars

        if remaining <= 0:
            break

        # Format research context
        header = f"[Source {len(sources) + 1}] Chunk ID: {chunk_id}\n"

        pmid = metadata.get("pmid")
        if pmid:
            header += f"PMID: {pmid}\n"

        header += f"Rank: {rank}\n"
        content = header + f"Research Text: {text.strip()}\n"

        # Respect context character budget
        if len(content) > remaining:
            if remaining < 100:
                break
            content = content[:remaining]

        context_parts.append(content)
        total_chars += len(content)

        sources.append({
            "source_number": len(sources) + 1,
            "chunk_id": chunk_id,
            "pmid": pmid,
            "rank": rank,
            "rrf_score": chunk.get("rrf_score"),
            "retrieval_source": chunk.get("retrieval_source")
        })

    return {
        "query": query,
        "context": "\n".join(context_parts),
        "sources": sources,
        "total_chunks": len(sources),
        "total_characters": total_chars
    }
