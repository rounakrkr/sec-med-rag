
import json
from pathlib import Path


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input and output paths
INPUT_FILE = BASE_DIR / "data" / "raw" / "pubmed_data.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "cleaned_data.json"


def normalize_text(text):
    """
    Remove unnecessary spaces and line breaks.
    """

    if not isinstance(text, str):
        return ""

    return " ".join(text.split())


def clean_papers(papers):
    """
    Remove duplicate and incomplete research papers.
    """

    cleaned_papers = []
    seen_pmids = set()

    duplicate_count = 0
    missing_count = 0

    for paper in papers:

        pmid = normalize_text(paper.get("pmid", ""))
        title = normalize_text(paper.get("title", ""))
        abstract = normalize_text(paper.get("abstract", ""))

        # Skip incomplete papers
        if not pmid or not title or not abstract:
            missing_count += 1
            continue

        # Remove duplicate papers
        if pmid in seen_pmids:
            duplicate_count += 1
            continue

        seen_pmids.add(pmid)

        authors = paper.get("authors", [])

        # Preserve year as an integer
        year = paper.get("year")

        if isinstance(year, str):
            year = int(year) if year.isdigit() else None

        cleaned_paper = {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "year": year,
            "journal": normalize_text(paper.get("journal", ""))
        }

        cleaned_papers.append(cleaned_paper)

    return cleaned_papers, duplicate_count, missing_count


def main():

    # Read raw PubMed data
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        papers = json.load(file)

    print("Total papers loaded:", len(papers))

    # Clean papers
    cleaned_papers, duplicate_count, missing_count = clean_papers(papers)

    # Create output directory
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned data
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            cleaned_papers,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nData Cleaning Completed!")
    print("Original papers:", len(papers))
    print("Cleaned papers:", len(cleaned_papers))
    print("Duplicates removed:", duplicate_count)
    print("Incomplete papers skipped:", missing_count)
    print("Saved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

