"""
P7: Analyzing Thematic Alignment in Scientific Journals
Fixed, end-to-end pipeline (single-file) to collect article abstracts, model the journal's
Aims & Scope, compute alignment scores and produce exploratory visualizations.

How to use:
1. Create and activate a Python 3.12 virtualenv.
2. Install dependencies (see bottom of this file).
3. Edit CONFIG section (JOURNAL_NAME, START_YEAR, END_YEAR, and fill AIMS_SCOPE_TEXT or set AIMS_SCOPE_URL).
4. Run: python P7_fixed_pipeline.py

Notes:
- By default this uses the Semantic Scholar Graph API for collection.
  You may need to provide an API key (optional) to increase rate limits.
- The script caches results to disk (data/{journal_slug}.parquet) so reruns are fast.
- The core alignment metric is cosine similarity between sentence-transformers
  embeddings of the Aims & Scope and each abstract.

"""

import os
import time
import re
from typing import List, Optional

import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()  # loads variables from .env into environment


# ---------------------------
# CONFIG
# ---------------------------
JOURNAL_NAME = "npj Systems Biology and Applications"  # Replace with your target journal name (exact string used on Semantic Scholar)
START_YEAR = 2018
END_YEAR = 2023
MAX_PER_YEAR = 500  # maximum hits to attempt per year (tune for API limits)
DATA_DIR = "data"
CACHE_FILE = os.path.join(DATA_DIR, f"{re.sub(r'\\W+','_', JOURNAL_NAME).lower()}_{START_YEAR}_{END_YEAR}.parquet")

# Aims & Scope: either fill AIMS_SCOPE_TEXT or set AIMS_SCOPE_URL to fetch automatically
AIMS_SCOPE_TEXT = """
npj Systems Biology and Applications considers all aspects of research covering computational and mathematical approaches to analysis and modeling of complex biological systems.

The journal covers a broad range of topics including but not limited to: 

Computational modeling of biological systems
Application of systems biology approaches to disease modeling, pharmacology, drug discovery, biotechnology, and industry
Network biology and interactome analysis
Multi-omics data integration
Synthetic biology and metabolic engineering
Single-cell systems biology
Systems immunology and host-pathogen interactions
Systems neuroscience and brain function
Environmental systems biology
Evolutionary systems biology
The journal offers more choice to Nature Portfolio authors who are seeking a fully open-access and more inclusive platform for publishing their work. The journal is led by systems biology experts who collaborate to cultivate high-quality research. As part of the npj Series, this journal focuses on fostering global partnerships with the research community and other Springer Nature journals.
"""
AIMS_SCOPE_URL: Optional[str] = None  # e.g. 'https://journals.example.org/aims-and-scope'

# Semantic Scholar API settings
SS_API_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"
SS_API_KEY = os.getenv("SS_API_KEY", None)
SS_PAGE_SIZE = 100  # max allowed by API currently; we page with offset

# Embedding model
EMBEDDING_MODEL = "all-mpnet-base-v2"  # you can change to a lighter/heavier model
EMBED_BATCH_SIZE = 32

# ---------------------------
# Utilities
# ---------------------------

def slugify(s: str) -> str:
    return re.sub(r"\\W+", "_", s).strip("_").lower()


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


# ---------------------------
# Data collection (Semantic Scholar)
# ---------------------------

def search_semantic_scholar(query: str, limit: int = 100, offset: int = 0, fields: str = None):
    """Perform a paginated search against Semantic Scholar Graph API.
    Returns JSON dict.
    """
    params = {
        "query": query,
        "limit": limit,
        "offset": offset,
    }
    if fields:
        params["fields"] = fields

    headers = {}
    if SS_API_KEY:
        headers["x-api-key"] = SS_API_KEY

    resp = requests.get(SS_API_BASE, params=params, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Semantic Scholar API error {resp.status_code}: {resp.text}")
    return resp.json()


def collect_journal_abstracts(journal_name: str, start_year: int, end_year: int, max_per_year: int = 500) -> pd.DataFrame:
    """Collect abstracts for papers that list `journal_name` as venue (or match in metadata).

    Returns a DataFrame with columns: paperId, title, abstract, year, venue, url, doi
    """
    ensure_data_dir()
    all_records = []
    fields = "paperId,title,abstract,year,venue,url,externalIds,venue"  # choose fields you need

    for year in range(start_year, end_year + 1):
        print(f"Collecting year {year}...")
        offset = 0
        collected = 0
        pbar = tqdm(total=min(max_per_year, 2000), desc=f"{year}")

        while collected < max_per_year:
            query = f'{journal_name} {year}'
            try:
                result = search_semantic_scholar(query, limit=SS_PAGE_SIZE, offset=offset, fields=fields)
            except RuntimeError as e:
                print("API error, sleeping 10s...", e)
                time.sleep(10)
                continue

            papers = result.get("data") or result.get("papers") or []
            if not papers :
                break

            for p in papers:
                # Only keep those with abstracts
                abstract = p.get("abstract")
                if not abstract:
                    continue
                # Basic normalization
                venue = p.get("venue") or ""

                record = {
                    "paperId": p.get("paperId"),
                    "title": p.get("title"),
                    "abstract": abstract,
                    "year": p.get("year"),
                    "venue": venue,
                    "url": p.get("url"),
                    "doi": (p.get("externalIds") or {}).get("DOI"),
                }
                all_records.append(record)
                collected += 1
                pbar.update(1)

                if collected >= max_per_year:
                    break
            if len(papers) < SS_PAGE_SIZE:
                break  # no more pages
            offset += SS_PAGE_SIZE
            # Respect rate limits
            time.sleep(0.2)

        pbar.close()

    df = pd.DataFrame(all_records)
    # Deduplicate by paperId or title+year
    if "paperId" in df.columns:
        df = df.drop_duplicates(subset=["paperId"]).reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=["title", "year"]).reset_index(drop=True)

    return df


# ---------------------------
# Text preprocessing
# ---------------------------

def clean_text(s: Optional[str]) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    # Remove excessive whitespace
    s = re.sub(r"\\s+", " ", s)
    return s


# ---------------------------
# Embeddings and alignment
# ---------------------------

def build_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    return model


def embed_texts(model: SentenceTransformer, texts: List[str], batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    texts = [clean_text(t) for t in texts]
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def compute_alignment_scores(embeddings: np.ndarray, aims_emb: np.ndarray) -> np.ndarray:
    # embeddings: (N, D); aims_emb: (D,) or (1, D)
    if aims_emb.ndim == 1:
        aims_emb = aims_emb.reshape(1, -1)
    sims = cosine_similarity(embeddings, aims_emb).reshape(-1)
    return sims


# ---------------------------
# Analysis & Visuals
# ---------------------------

def analyze_and_plot(df: pd.DataFrame, score_col: str = "alignment_score", output_prefix: str = "plots"):
    os.makedirs(output_prefix, exist_ok=True)

    # Histogram
    plt.figure(figsize=(8, 5))
    plt.hist(df[score_col].dropna(), bins=30, edgecolor="black")
    plt.title("Distribution of alignment scores")
    plt.xlabel("Cosine similarity to Aims & Scope")
    plt.ylabel("Number of papers")
    fn = os.path.join(output_prefix, "alignment_histogram.png")
    plt.savefig(fn, dpi=150)
    plt.close()
    print("Saved histogram to", fn)

    # Trend over years
    if "year" in df.columns:
        yearly = df.groupby("year")[score_col].mean().reset_index()
        plt.figure(figsize=(8, 5))
        plt.plot(yearly["year"], yearly[score_col], marker="o")
        plt.title("Mean alignment score by year")
        plt.xlabel("Year")
        plt.ylabel("Mean alignment score")
        fn = os.path.join(output_prefix, "alignment_by_year.png")
        plt.savefig(fn, dpi=150)
        plt.close()
        print("Saved yearly trend to", fn)

    # Top/bottom samples
    topk = df.nlargest(10, score_col)[["title", "year", score_col, "url"]]
    botk = df.nsmallest(10, score_col)[["title", "year", score_col, "url"]]
    topk.to_csv(os.path.join(output_prefix, "top10.csv"), index=False)
    botk.to_csv(os.path.join(output_prefix, "bottom10.csv"), index=False)
    print("Saved top10/bottom10 csvs")


# ---------------------------
# Main pipeline
# ---------------------------

def main():
    ensure_data_dir()

    # Step 0: load or fetch data
    if os.path.exists(CACHE_FILE):
        print("Loading cached corpus from", CACHE_FILE)
        df = pd.read_parquet(CACHE_FILE)
    else:
        print("Collecting articles from Semantic Scholar...")
        df = collect_journal_abstracts(JOURNAL_NAME, START_YEAR, END_YEAR, MAX_PER_YEAR)
        # Basic cleaning
        df["abstract"] = df["abstract"].fillna("").astype(str).map(clean_text)
        df.to_parquet(CACHE_FILE, index=False)
        print("Saved corpus to", CACHE_FILE)

    print(f"Corpus size: {len(df)} papers")

    # Step 1: ensure we have Aims & Scope
    global AIMS_SCOPE_TEXT
    if (not AIMS_SCOPE_TEXT or AIMS_SCOPE_TEXT.strip() == "") and AIMS_SCOPE_URL:
        print("Fetching Aims & Scope from URL (simple fetch, please verify manually)")
        try:
            r = requests.get(AIMS_SCOPE_URL, timeout=20)
            r.raise_for_status()
            # Very simple heuristic: take body text — user should replace this with a better selector
            text = re.sub(r"<[^>]+>", " ", r.text)
            AIMS_SCOPE_TEXT = text[:2000]
        except Exception as e:
            print("Failed to fetch Aims & Scope automatically:", e)

    if not AIMS_SCOPE_TEXT or AIMS_SCOPE_TEXT.strip() == "":
        print("AIMS_SCOPE_TEXT is empty. Please edit the top of this script and paste the journal's aims & scope.")
        return

    # Step 2: Build embedding model
    model = build_embedding_model()

    # Embed aims and abstracts
    print("Embedding Aims & Scope (may take a few seconds)...")
    aims_emb = embed_texts(model, [AIMS_SCOPE_TEXT])[0]

    print("Embedding abstracts...")
    abstracts = df["abstract"].tolist()
    emb = embed_texts(model, abstracts)

    # Step 3: Compute alignment scores
    scores = compute_alignment_scores(emb, aims_emb)
    df["alignment_score"] = scores

    # Step 4: Save and analyze
    out_csv = os.path.join(DATA_DIR, f"{slugify(JOURNAL_NAME)}_scored.csv")
    df.to_csv(out_csv, index=False)
    print("Saved scored corpus to", out_csv)

    analyze_and_plot(df)

    print("Done. Inspect the plots/CSV in the data/ and plots/ folders.")


if __name__ == "__main__":
    main()


# ---------------------------
# Dependencies (install in your venv)
# ---------------------------
# pip install --upgrade pip setuptools wheel
# pip install requests pandas numpy tqdm scikit-learn sentence-transformers matplotlib
# Optional (for better topic analysis): pip install bertopic
# If you run on macOS Intel / Python 3.12, make sure torch is installed correctly if you plan to use GPU features
# ---------------------------
