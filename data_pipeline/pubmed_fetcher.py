
import json
import requests
import xml.etree.ElementTree as ET
import re

from datetime import date
from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

OUTPUT_FILE = BASE_DIR / "data" / "raw" / "pubmed_data.json"

MIN_YEAR = 2018
MAX_YEAR = date.today().year

MIN_WORDS = 40

MAX_RESULTS = 500

BATCH_SIZE = 100


# --------------------------------------------------
# 2. SEARCH PUBMED
# --------------------------------------------------

def search_pubmed(query, max_results=MAX_RESULTS):

    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance"
    }

    response = requests.get(
        SEARCH_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    paper_ids = result["esearchresult"]["idlist"]

    return paper_ids


# --------------------------------------------------
# 3. EXTRACT PUBLICATION YEAR
# --------------------------------------------------

def extract_year(article):

    year_text = article.findtext(
        ".//PubDate/Year"
    )

    if not year_text:

        year_text = article.findtext(
            ".//ArticleDate/Year"
        )

    if not year_text:

        medline_date = article.findtext(
            ".//PubDate/MedlineDate",
            default=""
        )

        match = re.search(r"\b(19|20)\d{2}\b", medline_date)

        if match:
            year_text = match.group()

    try:
        return int(year_text) if year_text else None

    except ValueError:
        return None


# --------------------------------------------------
# 4. FETCH PAPER DETAILS IN BATCHES
# --------------------------------------------------

def fetch_papers(paper_ids):

    if not paper_ids:
        return []

    papers = []

    skipped_year = 0
    skipped_abstract = 0

    for start in range(0, len(paper_ids), BATCH_SIZE):

        batch_ids = paper_ids[start:start + BATCH_SIZE]

        print(
            f"\nFetching batch "
            f"{start // BATCH_SIZE + 1} "
            f"({len(batch_ids)} papers)..."
        )

        params = {
            "db": "pubmed",
            "id": ",".join(batch_ids),
            "retmode": "xml"
        }

        response = requests.post(
            FETCH_URL,
            data=params,
            timeout=120
        )

        response.raise_for_status()

        root = ET.fromstring(response.content)

        articles = root.findall(".//PubmedArticle")

        for article in articles:

            pmid = article.findtext(
                ".//MedlineCitation/PMID",
                default=""
            )

            title_element = article.find(".//ArticleTitle")

            title = (
                "".join(title_element.itertext())
                if title_element is not None
                else ""
            )

            abstract_elements = article.findall(
                ".//Abstract/AbstractText"
            )

            abstract = " ".join(
                "".join(element.itertext())
                for element in abstract_elements
            ).strip()

            year = extract_year(article)

            # Filter publication year
            if year is None or not (MIN_YEAR <= year <= MAX_YEAR):

                skipped_year += 1
                continue

            # Filter short abstracts
            if len(abstract.split()) < MIN_WORDS:

                skipped_abstract += 1
                continue

            authors = []

            for author in article.findall(".//AuthorList/Author"):

                first = author.findtext(
                    "ForeName",
                    default=""
                )

                last = author.findtext(
                    "LastName",
                    default=""
                )

                name = f"{first} {last}".strip()

                if name:
                    authors.append(name)

            journal = article.findtext(
                ".//Journal/Title",
                default=""
            )

            papers.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "year": year,
                "journal": journal
            })

    print("\nFiltering summary:")

    print("Skipped due to year:", skipped_year)

    print("Skipped due to short abstract:", skipped_abstract)

    return papers


# --------------------------------------------------
# 5. SAVE PAPERS
# --------------------------------------------------

def save_papers(papers):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            papers,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSuccessfully saved papers:", len(papers))

    print("File:", OUTPUT_FILE)


# --------------------------------------------------
# 6. MAIN FUNCTION
# --------------------------------------------------

def main():

    query = (
        '("Diabetes Mellitus"[MeSH Terms]) '
        'AND hasabstract '
        f'AND ("{MIN_YEAR}"[Date - Publication] : '
        f'"{MAX_YEAR}"[Date - Publication])'
    )

    print("Searching PubMed...")

    print(f"Publication year: {MIN_YEAR}-{MAX_YEAR}")

    print("Minimum abstract words:", MIN_WORDS)

    print("Maximum search results:", MAX_RESULTS)

    paper_ids = search_pubmed(query)

    print("\nTotal paper IDs found:", len(paper_ids))

    print("\nFetching paper details...")

    papers = fetch_papers(paper_ids)

    save_papers(papers)


if __name__ == "__main__":
    main()
