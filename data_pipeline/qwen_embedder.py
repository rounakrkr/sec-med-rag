import math
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


# --------------------------------------------------
# 1. API CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")


# --------------------------------------------------
# 2. RETRY CONFIGURATION
# --------------------------------------------------

MAX_RETRIES = 5
MIN_RETRY_DELAY = 0.0
MAX_RETRY_DELAY = 60.0

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


# --------------------------------------------------
# 3. QUERY INSTRUCTION
# --------------------------------------------------

QUERY_INSTRUCTION = (
    "Given a medical research question, retrieve relevant "
    "medical literature passages that answer the question"
)


# --------------------------------------------------
# 4. GET API CONFIGURATION & RETRY HELPER
# --------------------------------------------------

def get_api_configuration():
    """Read embedding API configuration dynamically from environment variables."""
    base_url = (os.getenv("BASE_URL") or "").strip()
    api_key = (os.getenv("API_KEY") or "").strip()
    model = (os.getenv("MODEL") or "").strip()

    if not base_url or not api_key or not model:
        raise ValueError(
            "Missing API configuration in .env file."
        )

    url = f"{base_url.rstrip('/')}/embeddings"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    return url, headers, model


def parse_retry_after(retry_after, attempt: int) -> float:
    """
    Parse and bound a Retry-After header value into [0.0, 60.0],
    falling back to exponential backoff when missing, invalid, or non-finite.
    """
    fallback = float(min(2 ** (attempt - 1), 30))
    if retry_after is None:
        return fallback

    try:
        parsed = float(str(retry_after).strip())
    except (TypeError, ValueError):
        return fallback

    if not math.isfinite(parsed):
        return fallback

    return max(MIN_RETRY_DELAY, min(parsed, MAX_RETRY_DELAY))


# --------------------------------------------------
# 5. BATCH DOCUMENT EMBEDDINGS WITH RETRY
# --------------------------------------------------

def embed_texts(texts):

    if not isinstance(texts, list) or not texts:
        raise ValueError(
            "Input must be a non-empty list of texts."
        )

    for text in texts:

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "All input texts must be non-empty strings."
            )

    url, headers, model = get_api_configuration()

    payload = {
        "model": model,
        "input": texts,
    }

    response = None

    for attempt in range(1, MAX_RETRIES + 1):

        print(
            f"API request: Attempt {attempt}/{MAX_RETRIES}"
        )

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=120,
            )
        except (requests.ConnectionError, requests.Timeout):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** (attempt - 1), 30))
            continue

        if response.status_code in RETRYABLE_STATUS_CODES:

            if attempt == MAX_RETRIES:
                response.raise_for_status()

            delay = parse_retry_after(
                response.headers.get("Retry-After"),
                attempt=attempt,
            )

            print(
                f"API error {response.status_code}. "
                f"Retrying after {delay} seconds..."
            )

            time.sleep(delay)
            continue

        response.raise_for_status()
        break

    result = response.json()

    data = result["data"]

    data = sorted(
        data,
        key=lambda item: item["index"],
    )

    embeddings = [
        item["embedding"]
        for item in data
    ]

    if len(embeddings) != len(texts):
        raise ValueError(
            "API returned an unexpected number of embeddings."
        )

    return embeddings


# --------------------------------------------------
# 6. SINGLE DOCUMENT EMBEDDING
# --------------------------------------------------

def embed_text(text):

    embeddings = embed_texts([text])

    return embeddings[0]


# --------------------------------------------------
# 7. QUERY EMBEDDING
# --------------------------------------------------

def embed_query(query):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Query must be a non-empty string."
        )

    instructed_query = (
        f"Instruct: {QUERY_INSTRUCTION}\n"
        f"Query: {query.strip()}"
    )

    embeddings = embed_texts([instructed_query])

    return embeddings[0]


# --------------------------------------------------
# 8. TESTING
# --------------------------------------------------

def main():

    sample_texts = [
        "Diabetes is a chronic disease.",
        "Insulin helps regulate blood glucose.",
    ]

    print("Testing Qwen3 Batch Embedding API...")

    embeddings = embed_texts(sample_texts)

    print("\nDocument embeddings generated successfully!")
    print("Total embeddings:", len(embeddings))
    print("Vector dimensions:", len(embeddings[0]))
    print("First 5 values:", embeddings[0][:5])

    print("\nTesting Query Embedding...")

    query = "What are the treatments for diabetes?"

    query_embedding = embed_query(query)

    print("Query embedding generated successfully!")
    print("Query vector dimensions:", len(query_embedding))


if __name__ == "__main__":
    main()
