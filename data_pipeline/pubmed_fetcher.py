
import json
import requests
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

OUTPUT_FILE = BASE_DIR / "data" / "raw" / "pubmed_data.json"


def search_pubmed(query, max_results=5):

    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json"
    }

    response = requests.get(SEARCH_URL, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    return data["esearchresult"]["idlist"]


def fetch_papers(paper_ids):

    if not paper_ids:
        return []

    params = {
        "db": "pubmed",
        "id": ",".join(paper_ids),
        "retmode": "xml"
    }

    response = requests.get(FETCH_URL, params=params, timeout=60)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    articles = root.findall(".//PubmedArticle")

    papers = []

    for article in articles:

        pmid = article.findtext(".//PMID", default="")

        title_element = article.find(".//ArticleTitle")
        title = "".join(title_element.itertext()) if title_element is not None else ""

        abstract_elements = article.findall(".//Abstract/AbstractText")
        abstract = " ".join(
            "".join(element.itertext())
            for element in abstract_elements
        )

        authors = []

        for author in article.findall(".//AuthorList/Author"):
            first = author.findtext("ForeName", default="")
            last = author.findtext("LastName", default="")
            name = f"{first} {last}".strip()

            if name:
                authors.append(name)

        year = article.findtext(".//PubDate/Year", default="")
        journal = article.findtext(".//Journal/Title", default="")

        papers.append({
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "year": year,
            "journal": journal
        })

    return papers


def save_papers(papers):

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(papers, file, indent=4, ensure_ascii=False)

    print(f"Saved {len(papers)} papers.")
    print("File:", OUTPUT_FILE)


def main():

    query = "diabetes"

    print("Searching PubMed...")

    paper_ids = search_pubmed(query, max_results=5)

    print("Paper IDs:", paper_ids)

    print("Fetching paper details...")

    papers = fetch_papers(paper_ids)

    save_papers(papers)


if __name__ == "__main__":
    main()
