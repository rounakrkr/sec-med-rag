import json
import math
import os
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_pipeline.qwen_embedder import embed_texts  # noqa: E402


INPUT_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "embedded_chunks.json"

BATCH_SIZE = 16


def get_expected_dimensions(expected_dimensions: int | None = None) -> int | None:
    """
    Resolve configured expected embedding dimensions from argument or
    EMBEDDING_DIMENSIONS env var. Returns None to infer from the first valid vector.
    """
    if expected_dimensions is not None:
        if (
            not isinstance(expected_dimensions, int)
            or isinstance(expected_dimensions, bool)
            or expected_dimensions <= 0
        ):
            raise ValueError("expected_dimensions must be a positive integer.")
        return expected_dimensions

    raw = (os.getenv("EMBEDDING_DIMENSIONS") or "").strip()
    if not raw:
        return None

    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(
            "EMBEDDING_DIMENSIONS must be a positive integer."
        ) from exc

    if parsed <= 0:
        raise ValueError("EMBEDDING_DIMENSIONS must be a positive integer.")
    return parsed


def save_chunks(chunks, output_file: Path = OUTPUT_FILE):
    """
    Atomically persist generated embeddings to JSON via a temp file + os.replace().
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(
                chunks,
                tmp_file,
                indent=2,
                ensure_ascii=False,
            )
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def is_valid_embedding(embedding, expected_dimensions: int | None = None) -> bool:
    """
    Validate that an embedding is a non-empty list of finite numeric values
    (explicitly rejecting booleans) matching expected_dimensions when specified.
    """
    if not isinstance(embedding, list) or not embedding:
        return False

    if expected_dimensions is not None and len(embedding) != expected_dimensions:
        return False

    for value in embedding:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False

        if not math.isfinite(value):
            return False

    return True


def generate_embeddings(
    chunks,
    output_file: Path = OUTPUT_FILE,
    batch_size: int = BATCH_SIZE,
    expected_dimensions: int | None = None,
):
    """
    Generate embeddings in batches with atomic checkpointing.
    Supports resuming after an interrupted run.
    """
    output_path = Path(output_file)
    resolved_dims = get_expected_dimensions(expected_dimensions)
    completed_chunks = {}

    # Load previously generated embeddings, if available
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as file:
            previous_chunks = json.load(file)

        if isinstance(previous_chunks, list):
            for chunk in previous_chunks:
                if not isinstance(chunk, dict) or "chunk_id" not in chunk:
                    continue
                embedding = chunk.get("embedding")
                if is_valid_embedding(embedding, expected_dimensions=resolved_dims):
                    if resolved_dims is None:
                        resolved_dims = len(embedding)
                    completed_chunks[chunk["chunk_id"]] = chunk

    # Identify chunks that still need embeddings
    pending_chunks = [
        chunk for chunk in chunks
        if chunk["chunk_id"] not in completed_chunks
    ]

    total_chunks = len(chunks)
    total_pending = len(pending_chunks)
    total_batches = math.ceil(total_pending / batch_size) if total_pending else 0

    print("Total chunks:", total_chunks)
    print("Already completed:", len(completed_chunks))
    print("Pending chunks:", total_pending)
    print("Batch size:", batch_size)
    print("API calls required:", total_batches)

    # Process pending chunks batch by batch
    for batch_number in range(total_batches):
        start = batch_number * batch_size
        end = start + batch_size
        batch = pending_chunks[start:end]

        print(f"\nProcessing batch {batch_number + 1}/{total_batches}")

        texts = [chunk["text"] for chunk in batch]

        try:
            embeddings = embed_texts(texts)

            if len(embeddings) != len(batch):
                raise ValueError(
                    "Number of returned embeddings does not match batch size."
                )

            for chunk, embedding in zip(batch, embeddings):
                if not is_valid_embedding(embedding, expected_dimensions=resolved_dims):
                    raise ValueError(
                        f"Invalid embedding for {chunk['chunk_id']}"
                    )

                if resolved_dims is None:
                    resolved_dims = len(embedding)

                final_chunk = {
                    "chunk_id": chunk["chunk_id"],
                    "pmid": chunk["pmid"],
                    "text": chunk["text"],
                    "embedding": embedding,
                    "metadata": chunk["metadata"],
                }

                completed_chunks[chunk["chunk_id"]] = final_chunk

            # Save atomically after every successful batch
            save_chunks(list(completed_chunks.values()), output_file=output_path)

            print("Batch embeddings generated:", len(batch))
            print("Total completed:", len(completed_chunks))

        except Exception as error:
            if completed_chunks:
                save_chunks(list(completed_chunks.values()), output_file=output_path)

            print("\nError in batch:", batch_number + 1)
            print("Error:", error)
            print("Completed embeddings have been saved.")
            raise

    # Arrange final chunks in original input order
    final_chunks = [
        completed_chunks[chunk["chunk_id"]]
        for chunk in chunks
    ]

    save_chunks(final_chunks, output_file=output_path)

    print("\nEmbedding generation completed!")
    print("Total embedded chunks:", len(final_chunks))
    print("Output file:", output_path)

    return final_chunks


def main():
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    generate_embeddings(chunks)


if __name__ == "__main__":
    main()
