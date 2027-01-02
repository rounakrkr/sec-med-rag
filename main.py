import argparse
import json
from pathlib import Path

from knowledge_graph.graph_builder import build_knowledge_graph
from knowledge_graph.graph_store import GraphStore
from vector_db.chroma_store import (
    get_collection,
    reset_collection,
    resolve_persist_dir,
)
from vector_db.ingestion import ingest_chunks


BASE_DIR = Path(__file__).resolve().parent
EMBEDDED_PATH = BASE_DIR / "data" / "processed" / "embedded_chunks.json"
SAMPLE_PATH = BASE_DIR / "data" / "sample_chunks.json"
BATCH_SIZE = 1000


def run_ingestion(
    data_path: Path | None = None,
    persist_dir: Path | None = None,
    graph_path: Path | None = None,
    reset_existing: bool = True,
) -> dict:
    """
    Ingest chunks into ChromaDB and rebuild the knowledge graph.
    By default resets the collection first so full re-ingestion reconciles
    stale records and avoids vector dimension mismatches.
    """
    if data_path is None:
        data_path = EMBEDDED_PATH if EMBEDDED_PATH.exists() else SAMPLE_PATH

    data_path = Path(data_path)
    with data_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Expected a JSON list of chunk records.")

    target_db = resolve_persist_dir(persist_dir)
    if reset_existing:
        reset_collection(persist_dir=target_db)
    else:
        get_collection(persist_dir=target_db)

    inserted = sum(
        ingest_chunks(chunks[start:start + BATCH_SIZE], persist_dir=target_db)
        for start in range(0, len(chunks), BATCH_SIZE)
    )
    graph_stats = build_knowledge_graph(chunks, GraphStore(storage_path=graph_path))
    total_records = get_collection(persist_dir=target_db).count()

    return {
        "source": data_path.name,
        "persist_dir": str(target_db),
        "inserted": inserted,
        "total_records": total_records,
        "graph": graph_stats,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Ingest medical literature chunks into ChromaDB and build the knowledge graph."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to chunks JSON (defaults to data/processed/embedded_chunks.json if present, else data/sample_chunks.json).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=None,
        help="Optional explicit ChromaDB persistence directory (overrides CHROMA_PERSIST_DIR).",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Upsert into the existing collection without clearing stale records first.",
    )
    args = parser.parse_args()

    summary = run_ingestion(
        data_path=args.data,
        persist_dir=args.persist_dir,
        reset_existing=not args.keep_existing,
    )

    print("\n--- Database Verification ---")
    print("Source:", summary["source"])
    print("ChromaDB path:", summary["persist_dir"])
    print("Inserted chunks:", summary["inserted"])
    print("Total records:", summary["total_records"])
    print("Graph:", summary["graph"])


if __name__ == "__main__":
    main()
