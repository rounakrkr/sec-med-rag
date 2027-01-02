import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"


# Curated biomedical & clinical concept vocabulary
MEDICAL_KEYWORDS = [
    "type 2 diabetes",
    "type 1 diabetes",
    "insulin resistance",
    "physical activity",
    "blood glucose",
    "cardiovascular disease",
    "metabolic syndrome",
    "diabetes",
    "glucose",
    "glycemic",
    "hba1c",
    "insulin",
    "metformin",
    "cancer",
    "tumor",
    "therapy",
    "treatment",
    "disease",
    "patient",
    "clinical",
    "diagnosis",
    "surgery",
    "blood",
    "cardiovascular",
    "hypertension",
    "cholesterol",
    "stroke",
    "infection",
    "drug",
    "medication",
    "mortality",
    "risk",
    "health",
    "obesity",
    "inflammation",
    "prevention",
    "sleep",
    "exercise",
    "diet",
    "metabolism",
    "metabolic",
    "neuropathy",
    "nephropathy",
    "retinopathy",
]


def extract_keywords(text):
    """
    Extract medical keywords and multi-word clinical phrases found in the chunk.
    """
    text_lower = str(text).lower()
    found_keywords = []

    for keyword in MEDICAL_KEYWORDS:
        pattern = r"\b" + re.escape(keyword) + r"\b"
        if re.search(pattern, text_lower):
            found_keywords.append(keyword)

    return found_keywords


def add_metadata(chunks):
    """
    Attach metadata to every chunk.
    """
    enriched_chunks = []

    for chunk in chunks:
        year_value = chunk.get("year")

        if isinstance(year_value, str) and year_value.isdigit():
            year_value = int(year_value)

        metadata = {
            "title": chunk.get("title", ""),
            "year": year_value,
            "section": "Abstract",
            "keywords": extract_keywords(chunk["text"]),
        }

        enriched_chunk = {
            **chunk,
            "metadata": metadata,
        }

        enriched_chunks.append(enriched_chunk)

    return enriched_chunks


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Total chunks loaded:", len(chunks))

    enriched_chunks = add_metadata(chunks)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            enriched_chunks,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nMetadata extraction completed!")
    print("Total chunks processed:", len(enriched_chunks))
    print("Saved file:", OUTPUT_FILE)

    if enriched_chunks:
        print("\nSample metadata:")
        print(json.dumps(enriched_chunks[0]["metadata"], indent=4))


if __name__ == "__main__":
    main()
