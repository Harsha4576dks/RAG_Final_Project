import json
import os
import urllib.request
from urllib.error import HTTPError

from dotenv import load_dotenv


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_EMBEDDING_MODEL = os.getenv(
    "GOOGLE_EMBEDDING_MODEL",
    "gemini-embedding-001",
)


def generate_google_embeddings(texts, task_type):
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing.")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GOOGLE_EMBEDDING_MODEL}:batchEmbedContents"
        f"?key={GOOGLE_API_KEY}"
    )

    requests = [
        {
            "model": f"models/{GOOGLE_EMBEDDING_MODEL}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
            "outputDimensionality": 768,
        }
        for text in texts
    ]

    payload = json.dumps({"requests": requests}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8")
        raise RuntimeError(
            f"Google embedding request failed ({error.code}): {details}"
        ) from error

    embeddings = result.get("embeddings", [])
    if len(embeddings) != len(texts):
        raise RuntimeError("Google returned an unexpected number of embeddings.")

    return [embedding["values"] for embedding in embeddings]
