import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "cleaned_data.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"

MAX_WORDS = 120


def split_into_sentences(text):
    """
    Split abstract into individual sentences.
    """

    sentences = re.split(r"(?<=[.!?])\s+", str(text).strip())

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def create_chunks(abstract, max_words=MAX_WORDS):
    """
    Create sentence-aware chunks with overlap while strictly honoring max_words.
    """
    if not isinstance(max_words, int) or isinstance(max_words, bool) or max_words <= 0:
        raise ValueError("max_words must be a positive integer.")

    sentences = split_into_sentences(abstract)

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        words = sentence.split()
        sentence_word_count = len(words)

        # Handle sentences longer than the limit
        if sentence_word_count > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_word_count = 0

            for i in range(0, sentence_word_count, max_words):
                part = words[i:i + max_words]
                chunks.append(" ".join(part))

            continue

        # Check whether sentence fits in current chunk
        if current_chunk and current_word_count + sentence_word_count > max_words:
            chunks.append(" ".join(current_chunk))

            # Keep the last sentence as overlap only when it fits within max_words
            overlap_sentence = current_chunk[-1]
            overlap_word_count = len(overlap_sentence.split())

            if overlap_word_count + sentence_word_count <= max_words:
                current_chunk = [overlap_sentence, sentence]
                current_word_count = overlap_word_count + sentence_word_count
            else:
                current_chunk = [sentence]
                current_word_count = sentence_word_count
        else:
            current_chunk.append(sentence)
            current_word_count += sentence_word_count

    # Save remaining sentences
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def process_papers(papers):
    all_chunks = []

    for paper in papers:
        pmid = paper["pmid"]
        abstract = paper["abstract"]

        paper_chunks = create_chunks(abstract)

        for index, chunk_text in enumerate(paper_chunks, start=1):
            all_chunks.append({
                "chunk_id": f"{pmid}_chunk_{index:03d}",
                "pmid": pmid,
                "text": chunk_text,
                "title": paper["title"],
                "authors": paper["authors"],
                "year": paper["year"],
                "journal": paper["journal"],
                "chunk_index": index,
                "total_chunks": len(paper_chunks),
            })

    return all_chunks


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        papers = json.load(file)

    print("Total papers loaded:", len(papers))

    chunks = process_papers(papers)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\nChunking completed!")
    print("Total papers:", len(papers))
    print("Total chunks:", len(chunks))
    print("Saved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
