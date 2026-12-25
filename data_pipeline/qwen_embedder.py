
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


def embed_text(text):
    """
    Convert text into an embedding vector using Qwen3 API.
    """

    if not BASE_URL or not API_KEY or not MODEL:
        raise ValueError("Missing API configuration in .env file.")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    url = f"{BASE_URL.rstrip('/')}/embeddings"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "input": text
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    embedding = result["data"][0]["embedding"]

    return embedding


def main():

    sample_text = (
        "Diabetes is a chronic disease that affects "
        "blood glucose regulation."
    )

    print("Testing Qwen3 Embedding API...")

    embedding = embed_text(sample_text)

    print("\nEmbedding generated successfully!")
    print("Vector dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])


if __name__ == "__main__":
    main()
