
import os
import chromadb
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")

# Read ChromaDB persistence directory from .env
chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "").strip()

if chroma_dir:
    DB_PATH = Path(chroma_dir).expanduser()
    if not DB_PATH.is_absolute():
        DB_PATH = BASE_DIR / DB_PATH
else:
    has_real_data = (BASE_DIR / "data" / "processed" / "embedded_chunks.json").exists()
    DB_PATH = BASE_DIR / ("chroma_data" if has_real_data else "chroma_sample")

# Create database directory
DB_PATH.mkdir(parents=True, exist_ok=True)

# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Create or connect to medical research collection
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
