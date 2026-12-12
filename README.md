# HomeMatch - LLM-Powered Property Recommender

HomeMatch matches a buyer's plain-English preferences to real estate listings using **semantic search** and then uses an LLM to rewrite each matching listing so it highlights what that buyer cares about - **without changing any facts** (price, bedrooms, size, location).

It is a small **Retrieval-Augmented Generation (RAG)** application built with **LangChain, OpenAI embeddings and ChromaDB**. Built as a hands-on project during Accenture's Generative AI training.

## How it works

```mermaid
flowchart LR
    A[GPT-3.5 generates<br/>synthetic listings] --> B[listings.txt]
    B --> C[OpenAI Embeddings]
    C --> D[(ChromaDB<br/>vector store)]
    E[Buyer preferences] --> F[Semantic search<br/>top-k matches]
    D --> F
    F --> G[GPT-3.5 rewrites listings<br/>facts preserved]
    G --> H[Personalized descriptions]
```

1. **Generate** diverse synthetic listings (neighborhood, price, bedrooms, bathrooms, size, descriptions).
2. **Embed** every listing with `OpenAIEmbeddings` and **store** the vectors in ChromaDB.
3. **Search** the vector store with the buyer's preferences to retrieve the top-k most relevant listings.
4. **Personalize** the retrieved listings with a prompt that forbids changing factual details.

## Tech stack

Python · LangChain · OpenAI GPT-3.5 · OpenAI Embeddings · ChromaDB · python-dotenv

## Getting started

```bash
git clone https://github.com/chaitanyasingh04/HomeMatch.git
cd HomeMatch

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then add your OPENAI_API_KEY
```

Requires Python 3.9 - 3.11 and an OpenAI API key. If your key comes from an OpenAI-compatible proxy (for example a training platform), also set `OPENAI_API_BASE` in `.env`.

## Usage

```bash
# use the included sample listings
python homematch.py --preferences "Modern home in a walkable area near cafes, 2-3 bedrooms, close to parks"

# generate a fresh set of synthetic listings first
python homematch.py --generate

# retrieve more matches
python homematch.py -k 5 -p "Family home with a backyard and good schools"
```

A walkthrough version of the same pipeline is in [`notebooks/HomeMatch.ipynb`](notebooks/HomeMatch.ipynb).

## Sample output

**Buyer preferences:** *modern home, walkable neighborhood, close to cafes and restaurants, 2-3 bedrooms, access to parks*

**Retrieved listing:**

```
Neighborhood: River North, Chicago, IL
Price: $600,000 | Bedrooms: 2 | Bathrooms: 2 | Size: 1,500 sqft
Description: Modern condo with skyline views. Open concept living area, gourmet kitchen, and spacious bedrooms.
```

**Personalized description:**

> Welcome to your modern oasis in River North, Chicago! This stunning condo offers skyline views and an open-concept living area perfect for entertaining. With 2 spacious bedrooms and a gourmet kitchen, it is ideal for anyone who wants a walkable neighborhood full of cafes and dining.

## Project structure

```
HomeMatch/
├── homematch.py          # CLI: generate -> embed -> search -> personalize
├── data/listings.txt     # sample synthetic listings
├── notebooks/HomeMatch.ipynb
├── requirements.txt
├── .env.example          # copy to .env and add your key
└── README.md
```

## Design notes

- **Facts are protected by prompt design:** the personalization prompt explicitly forbids changing price, bedrooms, bathrooms, size or location, so the LLM only changes emphasis and tone.
- **No duplicate vectors:** listings are stored with content-based IDs and de-duplicated, so re-running the pipeline never returns the same listing twice (a bug I hit when re-running notebook cells).
- **Secrets stay out of the code:** the API key is read from the environment / `.env`, which is git-ignored.

## Roadmap

- Filter on structured fields (price range, bedrooms) before semantic search - hybrid retrieval.
- Evaluate retrieval quality (precision@k) on a labelled set of buyer queries.
- Add a Streamlit UI for entering preferences.
- Add multimodal search: embed property photos with CLIP and match them against buyer preferences alongside the text.
- Automatically check that personalized text does not alter facts.

## License

MIT
