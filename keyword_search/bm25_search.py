
import re
from rank_bm25 import BM25Okapi

from vector_db.chroma_store import get_collection


def tokenize(text):
    """
    Convert text into lowercase words.
    """
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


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

    # Retrieve all stored documents
    data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = data["documents"]
    metadatas = data["metadatas"]
    ids = data["ids"]

    if not documents:
        return []

    # Tokenize all documents
    tokenized_documents = [
        tokenize(document) for document in documents
    ]

    # Create BM25 ranking model
    bm25 = BM25Okapi(tokenized_documents)

    # Tokenize user query
    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    # Calculate BM25 scores
    scores = bm25.get_scores(tokenized_query)

    # Sort documents by descending score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    retrieved_chunks = []

    for index in ranked_indices[:top_k]:

        # Ignore documents with no keyword relevance
        if scores[index] <= 0:
            continue

        retrieved_chunks.append({
            "chunk_id": ids[index],
            "text": documents[index],
            "metadata": metadatas[index],
            "bm25_score": float(scores[index]),
            "retrieval_source": "keyword"
        })

    return retrieved_chunks
