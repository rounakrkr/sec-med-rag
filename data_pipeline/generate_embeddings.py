
import json
from pathlib import Path

from data_pipeline.qwen_embedder import embed_text


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" / "embedded_chunks.json"
)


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


def generate_embeddings(chunks):
    """
    Generate embeddings for all chunks.
    Supports resuming after an interrupted run.
    """

    completed_chunks = {}

    # Load previously generated embeddings, if available
    if OUTPUT_FILE.exists():

        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            previous_chunks = json.load(file)

        for chunk in previous_chunks:

            if chunk.get("embedding"):
                completed_chunks[chunk["chunk_id"]] = chunk

    total_chunks = len(chunks)

    print("Total chunks:", total_chunks)
    print("Already completed:", len(completed_chunks))

    for index, chunk in enumerate(chunks, start=1):

        chunk_id = chunk["chunk_id"]

        # Skip chunks that already have embeddings
        if chunk_id in completed_chunks:
            print(f"Skipping {chunk_id}")
            continue

        print(f"\nGenerating embedding {index}/{total_chunks}")
        print("Chunk ID:", chunk_id)

        try:

            embedding = embed_text(chunk["text"])

            if not isinstance(embedding, list) or not embedding:
                raise ValueError("Invalid embedding received.")

            if len(embedding) != 4096:
                raise ValueError(
                    f"Expected 4096 dimensions, got {len(embedding)}"
                )

            # Keep only Team 1's required fields
            final_chunk = {
                "chunk_id": chunk["chunk_id"],
                "pmid": chunk["pmid"],
                "text": chunk["text"],
                "embedding": embedding,
                "metadata": chunk["metadata"]
            }

            completed_chunks[chunk_id] = final_chunk

            # Save after every successful API call
            save_chunks(list(completed_chunks.values()))

            print("Embedding dimensions:", len(embedding))
            print("Saved successfully.")

        except Exception as error:

            save_chunks(list(completed_chunks.values()))

            print("\nError while processing:", chunk_id)
            print("Error:", error)
            print("Completed embeddings have been saved.")

            raise

    final_chunks = list(completed_chunks.values())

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
