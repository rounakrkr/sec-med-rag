
import os
import requests
from pathlib import Path
from dotenv import load_dotenv


# Load environment variables from project root .env
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL = os.getenv("MODEL")


def get_api_configuration():
    """
    Validate and return API configuration.
    """

    if not BASE_URL or not API_KEY or not MODEL:
        raise ValueError("Missing API configuration in .env file.")

    url = f"{BASE_URL.rstrip('/')}/embeddings"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    return url, headers


def embed_texts(texts):
    """
    Generate embeddings for multiple texts in one API call.
    """

    if not isinstance(texts, list) or not texts:
        raise ValueError("Input must be a non-empty list of texts.")

    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("All input texts must be non-empty strings.")

    url, headers = get_api_configuration()

    payload = {
        "model": MODEL,
        "input": texts
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    data = result["data"]

    # Sort embeddings according to their original input index
    data = sorted(data, key=lambda item: item["index"])

    embeddings = [
        item["embedding"]
        for item in data
    ]

    if len(embeddings) != len(texts):
        raise ValueError("API returned an unexpected number of embeddings.")

    return embeddings


def embed_text(text):
    """
    Generate embedding for a single text.
    """

    embeddings = embed_texts([text])

    return embeddings[0]


def main():

    sample_texts = [
        "Diabetes is a chronic disease.",
        "Insulin helps regulate blood glucose."
    ]

    print("Testing Qwen3 Batch Embedding API...")

    embeddings = embed_texts(sample_texts)

    print("\nEmbeddings generated successfully!")
    print("Total embeddings:", len(embeddings))
    print("Vector dimensions:", len(embeddings[0]))
    print("First 5 values:", embeddings[0][:5])


if __name__ == "__main__":
    main()
