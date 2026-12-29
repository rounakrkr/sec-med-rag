import json
from pathlib import Path

from knowledge_graph.graph_builder import build_knowledge_graph
from knowledge_graph.graph_store import GraphStore
from vector_db.chroma_store import get_collection
from vector_db.ingestion import ingest_chunks


BASE_DIR = Path(__file__).resolve().parent
EMBEDDED_PATH = BASE_DIR / "data" / "processed" / "embedded_chunks.json"
SAMPLE_PATH = BASE_DIR / "data" / "sample_chunks.json"
BATCH_SIZE = 1000


def main():
    data_path = EMBEDDED_PATH if EMBEDDED_PATH.exists() else SAMPLE_PATH

    with open(data_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    inserted = sum(
        ingest_chunks(chunks[start:start + BATCH_SIZE])
        for start in range(0, len(chunks), BATCH_SIZE)
    )
    graph_stats = build_knowledge_graph(chunks, GraphStore())

    print("\n--- Database Verification ---")
    print("Source:", data_path.name)
    print("Inserted chunks:", inserted)
    print("Total records:", get_collection().count())
    print("Graph:", graph_stats)


if __name__ == "__main__":
    main()
