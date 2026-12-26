
"""Retrieve relevant policy passages using Gemini embeddings.

Policy documents are split into overlapping chunks. Their embeddings are
cached locally so unchanged chunks do not need to be embedded again.
"""

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

POLICY_DIR = BASE_DIR / "policy_docs"
CACHE_FILE = BASE_DIR / "policy_cache.json"

EMBEDDING_MODEL = "gemini-embedding-001"

MAX_WORDS = 300
OVERLAP = 40
MIN_SIMILARITY = 0.45


_client = None


def get_client():
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing from .env")

        _client = genai.Client(api_key=api_key)

    return _client

def chunk_text(
    text: str,
    max_words: int = MAX_WORDS,
    overlap: int = OVERLAP,
) -> list[str]:
    """Split text into overlapping word-based chunks."""

    if max_words <= 0:
        raise ValueError("max_words must be greater than zero.")

    if overlap < 0 or overlap >= max_words:
        raise ValueError("overlap must be between 0 and max_words - 1.")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def generate_embedding(text: str, task_type: str) -> list[float]:
    """Generate an embedding vector for text."""

    if not text.strip():
        raise ValueError("Cannot generate an embedding for empty text.")

    response = get_client().models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )

    if not response.embeddings:
        raise RuntimeError("Gemini returned no embedding.")

    return list(response.embeddings[0].values)


def get_chunk_hash(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> str:
    """Create a cache key from the model, task type, and text."""

    payload = f"{EMBEDDING_MODEL}:{task_type}:{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_cache() -> dict[str, Any]:
    """Load cached vectors, or return an empty cache."""

    empty_cache = {
        "model": EMBEDDING_MODEL,
        "embeddings": {},
    }

    if not CACHE_FILE.exists():
        return empty_cache

    try:
        with CACHE_FILE.open("r", encoding="utf-8") as file:
            cache = json.load(file)

        if (
            cache.get("model") != EMBEDDING_MODEL
            or not isinstance(cache.get("embeddings"), dict)
        ):
            return empty_cache

        return cache

    except (json.JSONDecodeError, OSError):
        print("[CACHE WARNING] Cache could not be read. Rebuilding it.")
        return empty_cache


def save_cache(cache: dict[str, Any]) -> None:
    """Save cached vectors to disk."""

    with CACHE_FILE.open("w", encoding="utf-8") as file:
        json.dump(cache, file)


def get_or_create_embedding(
    text: str,
    cache: dict[str, Any],
    task_type: str,
) -> list[float]:
    """Reuse a cached vector or generate and cache a new one."""

    cache_key = get_chunk_hash(text, task_type)
    cached_vector = cache["embeddings"].get(cache_key)

    if isinstance(cached_vector, list) and cached_vector:
        return cached_vector

    vector = generate_embedding(text, task_type)
    cache["embeddings"][cache_key] = vector

    return vector


def build_policy_index() -> list[dict[str, Any]]:
    """Read policy files and build an index of embedded chunks."""

    if not POLICY_DIR.exists():
        raise FileNotFoundError(
            f"Policy directory not found: {POLICY_DIR}"
        )

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    if not policy_files:
        raise FileNotFoundError(
            f"No .txt policy documents found in {POLICY_DIR}"
        )

    cache = load_cache()
    documents = []

    for file_path in policy_files:
        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            print(f"[WARNING] Skipping empty policy file: {file_path.name}")
            continue

        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks, start=1):
            vector = get_or_create_embedding(
                chunk,
                cache,
                "RETRIEVAL_DOCUMENT",
            )

            documents.append({
                "source": file_path.name,
                "chunk_id": f"{file_path.stem}-{index}",
                "text": chunk,
                "embedding": vector,
            })

    save_cache(cache)

    print(f"[RAG] Indexed {len(documents)} policy chunks.")

    return documents


def cosine_similarity(
    a: list[float],
    b: list[float],
) -> float:
    """Measure the cosine similarity between two vectors."""

    if len(a) != len(b):
        raise ValueError("Embedding vectors must have the same dimensions.")

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def search_policy_docs(
    query: str,
    top_k: int = 3,
    documents: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return the top policy chunks relevant to a query."""

    if not query.strip():
        return []

    if top_k <= 0:
        return []

    if documents is None:
        documents = build_policy_index()

    if not documents:
        return []

    query_embedding = generate_embedding(
        query,
        "RETRIEVAL_QUERY",
    )

    results = []

    for document in documents:
        score = cosine_similarity(
            query_embedding,
            document["embedding"],
        )

        results.append({
            "source": document["source"],
            "chunk_id": document["chunk_id"],
            "similarity": round(score, 4),
            "text": document["text"],
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    relevant_results = [
        item
        for item in results
        if item["similarity"] >= MIN_SIMILARITY
    ]

    return relevant_results[:top_k]


def format_policy_results(
    results: list[dict[str, Any]],
) -> str:
    """Convert retrieval results into readable JSON."""

    if not results:
        return json.dumps({
            "found": False,
            "message": "No sufficiently relevant policy chunks found.",
        }, indent=2)

    return json.dumps({
        "found": True,
        "results": results,
    }, indent=2)


if __name__ == "__main__":
    documents = build_policy_index()

    questions = [
        "Can I get my money back?",
        "How long does shipping take?",
        "Can I cancel an order that has shipped?",
        "What happens if I receive a damaged product?",
        "Do you charge international customs fees?",
    ]

    for question in questions:
        print("\n" + "=" * 60)
        print("QUESTION:", question)

        results = search_policy_docs(
            question,
            top_k=3,
            documents=documents,
        )

        if not results:
            print("No sufficiently relevant policy passages found.")

        for result in results:
            print("\nSource:", result["source"])
            print("Chunk:", result["chunk_id"])
            print("Similarity:", result["similarity"])
            print("Content:", result["text"])
