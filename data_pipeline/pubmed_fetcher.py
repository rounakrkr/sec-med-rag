import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")

SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

OUTPUT_FILE = BASE_DIR / "data" / "raw" / "pubmed_data.json"

MIN_YEAR = 2018
MAX_YEAR = date.today().year
MIN_WORDS = 40
MAX_RESULTS = 500
BATCH_SIZE = 100

DEFAULT_NCBI_TOOL = "sec-med-rag"
MAX_RETRIES = 4
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

_last_request_ts = 0.0


def _ncbi_base_params() -> dict[str, str]:
    """Build standard NCBI E-utilities identification parameters."""
    params: dict[str, str] = {
        "tool": (os.getenv("NCBI_TOOL") or "").strip() or DEFAULT_NCBI_TOOL,
    }
    email = (os.getenv("NCBI_EMAIL") or "").strip()
    if email:
        params["email"] = email
    api_key = (os.getenv("NCBI_API_KEY") or "").strip()
    if api_key:
        params["api_key"] = api_key
    return params


def _throttle_ncbi() -> None:
    """Respect NCBI rate limits (<=3 req/s without key, <=10 req/s with key)."""
    global _last_request_ts
    min_interval = 0.12 if (os.getenv("NCBI_API_KEY") or "").strip() else 0.35
    now = time.monotonic()
    elapsed = now - _last_request_ts
    if _last_request_ts > 0 and elapsed < min_interval:
        time.sleep(min_interval - elapsed)
    _last_request_ts = time.monotonic()


def _parse_retry_after(retry_after, attempt: int) -> float:
    fallback = float(min(2 ** (attempt - 1), 30))
    if retry_after is None:
        return fallback
    try:
        parsed = float(str(retry_after).strip())
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(parsed):
        return fallback
    return max(0.0, min(parsed, 60.0))


def _request_with_retry(method: str, url: str, *, params=None, data=None, timeout: int = 30):
    """Execute an NCBI HTTP request with rate-limiting and retry/backoff."""
    response = None
    for attempt in range(1, MAX_RETRIES + 1):
        _throttle_ncbi()
        try:
            response = requests.request(
                method,
                url,
                params=params,
                data=data,
                timeout=timeout,
            )
        except (requests.ConnectionError, requests.Timeout):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** (attempt - 1), 30))
            continue

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt == MAX_RETRIES:
                response.raise_for_status()
            delay = _parse_retry_after(response.headers.get("Retry-After"), attempt)
            time.sleep(delay)
            continue

        response.raise_for_status()
        return response

    raise RuntimeError("NCBI request failed after retries.")


# --------------------------------------------------
# 2. SEARCH PUBMED
# --------------------------------------------------

def search_pubmed(query, max_results=MAX_RESULTS):
    params = {
        **_ncbi_base_params(),
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }

    response = _request_with_retry("GET", SEARCH_URL, params=params, timeout=30)

    try:
        result = response.json()
    except ValueError as exc:
        raise ValueError("PubMed esearch returned invalid JSON.") from exc

    esearch = result.get("esearchresult") if isinstance(result, dict) else None
    idlist = esearch.get("idlist") if isinstance(esearch, dict) else None
    if not isinstance(idlist, list):
        raise ValueError("PubMed esearch response missing esearchresult.idlist.")

    return [str(pmid) for pmid in idlist if str(pmid).strip()]


# --------------------------------------------------
# 3. EXTRACT PUBLICATION YEAR
# --------------------------------------------------

def extract_year(article):
    year_text = article.findtext(".//PubDate/Year")

    if not year_text:
        year_text = article.findtext(".//ArticleDate/Year")

    if not year_text:
        medline_date = article.findtext(".//PubDate/MedlineDate", default="")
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

        payload = {
            **_ncbi_base_params(),
            "db": "pubmed",
            "id": ",".join(batch_ids),
            "retmode": "xml",
        }

        response = _request_with_retry("POST", FETCH_URL, data=payload, timeout=120)

        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise ValueError("PubMed efetch returned malformed XML.") from exc

        articles = root.findall(".//PubmedArticle")

        for article in articles:
            pmid = article.findtext(".//MedlineCitation/PMID", default="")

            title_element = article.find(".//ArticleTitle")
            title = (
                "".join(title_element.itertext())
                if title_element is not None
                else ""
            )

            abstract_elements = article.findall(".//Abstract/AbstractText")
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
                first = author.findtext("ForeName", default="")
                last = author.findtext("LastName", default="")
                name = f"{first} {last}".strip()
                if name:
                    authors.append(name)

            journal = article.findtext(".//Journal/Title", default="")

            papers.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "year": year,
                "journal": journal,
            })

    print("\nFiltering summary:")
    print("Skipped due to year:", skipped_year)
    print("Skipped due to short abstract:", skipped_abstract)

    return papers


# --------------------------------------------------
# 5. SAVE PAPERS
# --------------------------------------------------

def save_papers(papers):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(papers, file, indent=4, ensure_ascii=False)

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
