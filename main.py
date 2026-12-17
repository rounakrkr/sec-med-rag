
import json

from pathlib import Path
from vector_db.ingestion import ingest_chunks
from vector_db.chroma_store import get_collection


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_chunks.json"


def main():

    # Load sample medical chunks
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Insert chunks into ChromaDB
    inserted = ingest_chunks(chunks)

    # Verify database records
    collection = get_collection()

    print("\n--- Database Verification ---")
    print("Inserted chunks:", inserted)
    print("Total records:", collection.count())


if __name__ == "__main__":
    main()
