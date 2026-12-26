
import json
import math
from pathlib import Path

from data_pipeline.qwen_embedder import embed_texts


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" / "embedded_chunks.json"
)

BATCH_SIZE = 16
EXPECTED_DIMENSIONS = 4096


def save_chunks(chunks):
    """
    Save generated embeddings to JSON.
    """

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )


def is_valid_embedding(embedding):
    """
    Check embedding dimensions and numeric values.
    """

    if not isinstance(embedding, list):
        return False

    if len(embedding) != EXPECTED_DIMENSIONS:
        return False

    for value in embedding:

        if not isinstance(value, (int, float)):
            return False

        if not math.isfinite(value):
            return False

    return True


def generate_embeddings(chunks):
    """
    Generate embeddings in batches.
    Supports resuming after an interrupted run.
    """

    completed_chunks = {}

    # Load previously generated embeddings, if available
    if OUTPUT_FILE.exists():

        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            previous_chunks = json.load(file)

        for chunk in previous_chunks:

            embedding = chunk.get("embedding")

            if is_valid_embedding(embedding):
                completed_chunks[chunk["chunk_id"]] = chunk

    # Identify chunks that still need embeddings
    pending_chunks = [
        chunk for chunk in chunks
        if chunk["chunk_id"] not in completed_chunks
    ]

    total_chunks = len(chunks)
    total_pending = len(pending_chunks)

    total_batches = math.ceil(total_pending / BATCH_SIZE)

    print("Total chunks:", total_chunks)
    print("Already completed:", len(completed_chunks))
    print("Pending chunks:", total_pending)
    print("Batch size:", BATCH_SIZE)
    print("API calls required:", total_batches)

    # Process pending chunks batch by batch
    for batch_number in range(total_batches):

        start = batch_number * BATCH_SIZE
        end = start + BATCH_SIZE

        batch = pending_chunks[start:end]

        print(
            f"\nProcessing batch "
            f"{batch_number + 1}/{total_batches}"
        )

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        try:

            embeddings = embed_texts(texts)

            if len(embeddings) != len(batch):
                raise ValueError(
                    "Number of returned embeddings does not match batch size."
                )

            for chunk, embedding in zip(batch, embeddings):

                if not is_valid_embedding(embedding):
                    raise ValueError(
                        f"Invalid embedding for {chunk['chunk_id']}"
                    )

                # Keep only Team 1's required fields
                final_chunk = {
                    "chunk_id": chunk["chunk_id"],
                    "pmid": chunk["pmid"],
                    "text": chunk["text"],
                    "embedding": embedding,
                    "metadata": chunk["metadata"]
                }

                completed_chunks[chunk["chunk_id"]] = final_chunk

            # Save after every successful batch
            save_chunks(list(completed_chunks.values()))

            print("Batch embeddings generated:", len(batch))
            print("Total completed:", len(completed_chunks))

        except Exception as error:

            save_chunks(list(completed_chunks.values()))

            print("\nError in batch:", batch_number + 1)
            print("Error:", error)
            print("Completed embeddings have been saved.")

            raise

    # Arrange final chunks in original input order
    final_chunks = [
        completed_chunks[chunk["chunk_id"]]
        for chunk in chunks
    ]

    save_chunks(final_chunks)

    print("\nEmbedding generation completed!")
    print("Total embedded chunks:", len(final_chunks))
    print("Output file:", OUTPUT_FILE)

    return final_chunks


def main():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    generate_embeddings(chunks)


if __name__ == "__main__":
    main()
