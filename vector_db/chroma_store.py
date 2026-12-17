
import chromadb
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Persistent database location
DB_PATH = BASE_DIR / "chroma_data"

# Create a persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Create or connect to our medical research collection
collection = client.get_or_create_collection(
    name="medical_research",
    metadata={
        "description": "Medical research paper embeddings",
        "hnsw:space": "cosine"
    }
)

def get_collection():
    """
    Returns the medical research collection.
    """
    return collection
