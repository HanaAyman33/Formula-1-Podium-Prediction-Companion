"""Compare configured model IDs with Groq's live model catalog without exposing credentials."""
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .config import MODELS


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        print("GROQ_API_KEY is missing")
        return
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)
    catalog = client.models.list()
    available = {entry.get("id") if isinstance(entry, dict) else entry.id for entry in catalog.data}
    for model in MODELS:
        status = "available" if model["id"] in available else "unavailable"
        if not model.get("enabled", True):
            status += " (disabled)"
        print(f"{model['id']}: {status}")


if __name__ == "__main__":
    main()
