"""HomeMatch - LLM-powered property recommendations.

Pipeline:
    1. (optional) generate synthetic listings with GPT-3.5
    2. embed listings and store them in a ChromaDB vector store
    3. semantic-search the store with a buyer's free-text preferences
    4. rewrite the top matches into personalized descriptions with GPT-3.5,
       without changing any factual detail (price, bedrooms, size, ...)

Usage:
    python homematch.py --preferences "modern, walkable, 2-3 bedrooms, near parks"
    python homematch.py --generate          # create fresh synthetic listings first
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

try:  # optional: load OPENAI_API_KEY from a local .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_LISTINGS = Path(__file__).parent / "data" / "listings.txt"
DEFAULT_PREFERENCES = (
    "Looking for a modern home in a walkable neighborhood, close to cafes and "
    "restaurants, with 2-3 bedrooms, and access to parks."
)

LISTING_PROMPT = """Generate {n} diverse real estate listings.

Each listing must contain:
- Neighborhood
- Price
- Bedrooms
- Bathrooms
- Size
- Description
- Neighborhood Description

Format every listing as plain "Field: value" lines, numbered, and separate listings with a blank line."""

PERSONALIZATION_PROMPT = """You are an experienced real estate agent.

Buyer preferences:
{preferences}

Property listings:
{listings}

Rewrite each listing description so it highlights the features most relevant to the buyer's preferences.
Do NOT change any factual information (price, bedrooms, bathrooms, size, location).
Keep each description appealing, personal and under 80 words. Number them to match the listings."""


# ---------------------------------------------------------------- data helpers
def load_listings(path: Path | str) -> list[str]:
    """Read a listings file and return one clean text block per listing."""
    raw = Path(path).read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if "Neighborhood:" in b]
    return [re.sub(r"^\d+\.\s*", "", b) for b in blocks]  # drop "7. " numbering


def dedupe(texts: list[str]) -> list[str]:
    seen, unique = set(), []
    for t in texts:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def stable_ids(texts: list[str]) -> list[str]:
    """Content-based ids so re-running never stores the same listing twice."""
    return [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]


# ------------------------------------------------------------------ LLM steps
def get_llm(temperature: float = 0.7):
    from langchain.chat_models import ChatOpenAI

    return ChatOpenAI(model="gpt-3.5-turbo", temperature=temperature)


def generate_listings(llm, path: Path | str, n: int = 10) -> list[str]:
    text = llm.predict(LISTING_PROMPT.format(n=n))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return load_listings(path)


def build_vector_store(listings: list[str], persist_dir: str | None = None):
    from langchain.embeddings import OpenAIEmbeddings
    from langchain.vectorstores import Chroma

    listings = dedupe(listings)
    return Chroma.from_texts(
        listings,
        OpenAIEmbeddings(),
        ids=stable_ids(listings),
        persist_directory=persist_dir,
    )


def search(store, preferences: str, k: int = 3) -> list[str]:
    docs = store.similarity_search(preferences, k=k)
    return dedupe([d.page_content for d in docs])


def personalize(llm, preferences: str, matches: list[str]) -> str:
    prompt = PERSONALIZATION_PROMPT.format(
        preferences=preferences.strip(), listings="\n\n".join(matches)
    )
    return llm.predict(prompt)


# ------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HomeMatch: personalized property recommendations")
    ap.add_argument("-p", "--preferences", default=DEFAULT_PREFERENCES, help="buyer preferences in plain English")
    ap.add_argument("-k", type=int, default=3, help="number of listings to retrieve")
    ap.add_argument("--listings", default=str(DEFAULT_LISTINGS), help="path to the listings text file")
    ap.add_argument("--generate", action="store_true", help="generate fresh synthetic listings with GPT first")
    ap.add_argument("--persist-dir", default=None, help="folder to persist the ChromaDB index (optional)")
    args = ap.parse_args(argv)

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.", file=sys.stderr)
        return 1

    llm = get_llm()
    listings = generate_listings(llm, args.listings) if args.generate else load_listings(args.listings)
    print(f"Loaded {len(listings)} listings")

    store = build_vector_store(listings, args.persist_dir)
    matches = search(store, args.preferences, args.k)

    print("\n=== Top matches (semantic search) ===")
    for i, m in enumerate(matches, 1):
        print(f"\n[{i}]\n{m}")

    print("\n=== Personalized descriptions ===\n")
    print(personalize(llm, args.preferences, matches))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
