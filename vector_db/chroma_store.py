import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables (handles Windows UTF-8 BOM safely)
load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")

COLLECTION_NAME = "medical_research"
COLLECTION_METADATA = {
    "description": "Medical research paper embeddings",
    "hnsw:space": "cosine",
}
DEFAULT_PERSIST_DIR = BASE_DIR / "chroma_sample"

_client = None
_collection = None
_active_persist_dir: Path | None = None
_collection_version = 0


def resolve_persist_dir(persist_dir: str | Path | None = None) -> Path:
    """
    Resolve the ChromaDB persistence directory explicitly without
    silently switching paths based on generated data files.
    """
    if persist_dir is not None and str(persist_dir).strip():
        raw = str(persist_dir).strip()
    else:
        raw = os.getenv("CHROMA_PERSIST_DIR", "").strip()

    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.resolve()

    return DEFAULT_PERSIST_DIR.resolve()


def get_collection_version() -> int:
    """Return a monotonic version counter incremented on collection resets/writes."""
    return _collection_version


def bump_collection_version() -> int:
    """Increment the collection version counter to invalidate downstream caches."""
    global _collection_version
    _collection_version += 1
    return _collection_version


def reset_client() -> None:
    """Clear cached ChromaDB client and collection handles (useful in tests)."""
    global _client, _collection, _active_persist_dir
    if _client is not None:
        try:
            system = getattr(_client, "_system", None)
            if system is not None and hasattr(system, "stop"):
                system.stop()
        except Exception:
            pass
        try:
            _client.clear_system_cache()
        except Exception:
            pass
    _client = None
    _collection = None
    _active_persist_dir = None
    bump_collection_version()


def _get_client(persist_dir: str | Path | None = None):
    global _client, _collection, _active_persist_dir
    target_dir = resolve_persist_dir(persist_dir)

    if _client is None or _active_persist_dir != target_dir:
        target_dir.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(target_dir))
        _collection = None
        _active_persist_dir = target_dir
        bump_collection_version()

    return _client


def get_collection(persist_dir: str | Path | None = None):
    """
    Lazily initialize and return the medical research ChromaDB collection.
    """
    global _collection
    client = _get_client(persist_dir)

    if _collection is None:
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata=COLLECTION_METADATA,
        )

    return _collection


def reset_collection(persist_dir: str | Path | None = None):
    """
    Delete and recreate the medical research collection so full re-ingestion
    clears stale records and prevents embedding dimension mismatches.
    """
    global _collection
    client = _get_client(persist_dir)

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        # Collection does not exist yet
        pass

    _collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata=COLLECTION_METADATA,
    )
    bump_collection_version()
    return _collection
