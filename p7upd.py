"""
P7: Analyzing Thematic Alignment in Scientific Journals (refactored)

Changes vs your original:
- Hard venue filtering (ensures papers are actually from the target journal)
- Title-based heuristic filtering to remove editorials/letters/recaps/etc.
- Aims & Scope cleaning (optional) + chunking (sentence/bullet chunks)
- Alignment score computed as max similarity over Aims chunks (also stores mean/top-k)
- Uses (title + abstract) for embeddings
- Adds sanity outputs: counts per year, removed percentages, missing abstracts
- Safer caching: cache stores the RAW collected df; scored output stored separately

How to run:
1) Create venv (Python 3.12)
2) pip install requests pandas numpy tqdm scikit-learn sentence-transformers matplotlib python-dotenv pyarrow
3) Fill CONFIG below
4) python P7_refactored_pipeline.py
"""

import os
import re
import time
from typing import List, Optional, Dict, Tuple

import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()


# ---------------------------
# CONFIG
# ---------------------------
JOURNAL_NAME = "AI Magazine"  # exact journal name you want to analyze (as it appears in venue metadata)
START_YEAR = 2018
END_YEAR = 2024
MAX_PER_YEAR = 800  # try higher; venue filter will reduce results
DATA_DIR = "data"
PLOTS_DIR = "plots"

SS_API_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"
SS_API_KEY = os.getenv("SS_API_KEY", None)
SS_PAGE_SIZE = 100

EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBED_BATCH_SIZE = 32

# Aims & Scope: paste clean scientific scope here (recommended)
# If you paste a full page, the cleaning+chunking will help, but it's best to remove marketing manually.
AIMS_SCOPE_TEXT = """
AI Magazine publishes accessible, high-impact articles on the science and engineering of artificial intelligence.
Topics include:
- AI methods and systems
- Machine learning and data-driven AI
- Knowledge representation and reasoning
- Planning and decision making
- Natural language processing
- Computer vision and perception
- Intelligent agents and multi-agent systems
- Robotics and embodied AI
- Human-centered and responsible AI
- Applications of AI in real-world domains
"""

AIMS_SCOPE_URL: Optional[str] = None  # optional: fetch from URL if you really want, but manual paste is safer.

# Heuristic filter for non-research / editorial-like items
# (Tune per journal. Keep it explainable in your report as "data curation".)
REMOVE_TITLE_PATTERNS = [
    r"\beditorial\b",
    r"\bletter\b",
    r"\bintroduction\b",
    r"\bforeword\b",
    r"\bafterword\b",
    r"\brecap\b",
    r"\bhighlights?\b",
    r"\bprogram\b",
    r"\bworkshop\b",
    r"\bconference\b",
    r"\bsymposium\b",
    r"\bcall for papers\b",
    r"\bfrom the editors?\b",
    r"\bnews\b",
    r"\belsewhere\b",
    r"\bbook review\b",
]

# Aims chunking
CHUNK_MIN_CHARS = 20
TOPK_FOR_TOPK_MEAN = 3  # store top-k mean score in addition to max


# ---------------------------
# Helpers
# ---------------------------
def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)


def slugify(s: str) -> str:
    return re.sub(r"\W+", "_", s).strip("_").lower()


def norm_text(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def norm_venue(s: str) -> str:
    # normalize venue strings for comparisons
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return s


def looks_like_editorial(title: str) -> bool:
    t = (title or "").strip().lower()
    if not t:
        return False
    pattern = "|".join(REMOVE_TITLE_PATTERNS)
    return bool(re.search(pattern, t))


def fetch_url_text(url: str, max_chars: int = 4000) -> str:
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    # very naive HTML stripping
    text = re.sub(r"<[^>]+>", " ", r.text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def clean_aims_text(text: str) -> str:
    """
    Light cleaning for Aims & Scope: remove obvious marketing phrases / boilerplate lines.
    Keep it explainable: "removed non-thematic publisher boilerplate to focus on scope topics".
    """
    t = norm_text(text)

    # remove common publisher boilerplate (very conservative)
    boiler = [
        r"\bopen access\b",
        r"\bnature portfolio\b",
        r"\bspringer\b",
        r"\bmore inclusive\b",
        r"\bfostering\b",
        r"\bglobal partnerships?\b",
        r"\bauthors?\b",
        r"\bhigh[- ]quality research\b",
        r"\bled by\b",
    ]
    for b in boiler:
        t = re.sub(b, " ", t, flags=re.IGNORECASE)

    t = re.sub(r"\s+", " ", t).strip()
    return t


def chunk_aims_text(text: str) -> List[str]:
    """
    Chunk aims/scope into bullet/sentence-like units for more faithful matching.
    - Splits on newlines, bullets, and sentence boundaries
    """
    t = text.replace("\r", "\n")
    # split bullets and line breaks first
    parts = []
    for line in t.split("\n"):
        line = line.strip()
        if not line:
            continue
        # remove leading bullet markers
        line = re.sub(r"^\s*[-•*]\s*", "", line)
        parts.append(line)

    # further split long lines into sentences
    chunks = []
    for p in parts:
        # split on period/question/exclamation but keep decent fragments
        sents = re.split(r"(?<=[.!?])\s+", p)
        for s in sents:
            s = s.strip(" -•*\t")
            if len(s) >= CHUNK_MIN_CHARS:
                chunks.append(s)

    # de-duplicate
    seen = set()
    out = []
    for c in chunks:
        key = c.lower()
        if key not in seen:
            out.append(c)
            seen.add(key)
    return out or [norm_text(text)]


# ---------------------------
# Semantic Scholar API
# ---------------------------
def search_semantic_scholar(query: str, limit: int, offset: int, fields: str) -> Dict:
    params = {"query": query, "limit": limit, "offset": offset, "fields": fields}
    headers = {}
    if SS_API_KEY:
        headers["x-api-key"] = SS_API_KEY

    resp = requests.get(SS_API_BASE, params=params, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Semantic Scholar API error {resp.status_code}: {resp.text}")
    return resp.json()


def collect_raw_candidates(journal_name: str, start_year: int, end_year: int, max_per_year: int) -> pd.DataFrame:
    """
    Collect a *candidate* pool for each year, then we will filter by venue strictly.
    This is necessary because /paper/search is query-based (not a guaranteed venue filter).
    """
    ensure_dirs()
    fields = "paperId,title,abstract,year,venue,url,externalIds"

    all_records = []
    for year in range(start_year, end_year + 1):
        print(f"\nCollecting candidates for year {year}...")
        offset = 0
        collected = 0

        # More targeted query than "journal year"
        # Includes quotes and the term "venue" is not an operator here, so we rely on post-filtering.
        query = f'"{journal_name}" {year}'

        pbar = tqdm(total=max_per_year, desc=f"{year}")
        while collected < max_per_year:
            try:
                result = search_semantic_scholar(query=query, limit=SS_PAGE_SIZE, offset=offset, fields=fields)
            except RuntimeError as e:
                print("API error, sleeping 10s...", e)
                time.sleep(10)
                continue

            papers = result.get("data") or []
            if not papers:
                break

            for p in papers:
                all_records.append(
                    {
                        "paperId": p.get("paperId"),
                        "title": p.get("title"),
                        "abstract": p.get("abstract"),
                        "year": p.get("year"),
                        "venue": p.get("venue"),
                        "url": p.get("url"),
                        "doi": (p.get("externalIds") or {}).get("DOI"),
                    }
                )
                collected += 1
                pbar.update(1)
                if collected >= max_per_year:
                    break

            if len(papers) < SS_PAGE_SIZE:
                break
            offset += SS_PAGE_SIZE
            time.sleep(0.2)

        pbar.close()

    df = pd.DataFrame(all_records)
    if len(df) == 0:
        return df

    # Deduplicate
    if "paperId" in df.columns and df["paperId"].notna().any():
        df = df.drop_duplicates(subset=["paperId"]).reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=["title", "year"]).reset_index(drop=True)

    return df


def filter_to_journal_and_articles(df: pd.DataFrame, journal_name: str) -> Tuple[pd.DataFrame, Dict[str, float]]:
    
    """
    Enforce:
    - venue matches journal (normalized string match)
    - has abstract (requirement: abstracts)
    - remove editorial-like titles (data curation)
    """
    for col in ["title", "abstract", "venue", "year"]:
        if col not in df.columns:
            df[col] = None
            
    stats = {}
    n0 = len(df)

    # Venue strict filter
    target = norm_venue(journal_name)
    df["venue_norm"] = df["venue"].fillna("").map(norm_venue)
    df1 = df[df["venue_norm"] == target].copy()
    stats["kept_after_venue_match"] = len(df1) / max(n0, 1)

    # Require abstract
    df1["abstract"] = df1["abstract"].fillna("").astype(str).map(norm_text)
    df2 = df1[df1["abstract"].str.len() > 0].copy()
    stats["kept_after_has_abstract"] = len(df2) / max(len(df1), 1)

    # Remove editorials etc.
    df2["is_editorial_like"] = df2["title"].fillna("").map(looks_like_editorial)
    df3 = df2[~df2["is_editorial_like"]].copy()
    stats["kept_after_editorial_filter"] = len(df3) / max(len(df2), 1)

    # Build final text for embeddings (title + abstract)
    df3["title"] = df3["title"].fillna("").astype(str).map(norm_text)
    df3["text"] = (df3["title"] + ". " + df3["abstract"]).map(norm_text)

    # Drop helper column
    df3 = df3.drop(columns=["venue_norm"])

    return df3.reset_index(drop=True), stats


# ---------------------------
# Embeddings + scoring
# ---------------------------
def build_embedding_model(model_name: str) -> SentenceTransformer:
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def embed_texts(model: SentenceTransformer, texts: List[str], batch_size: int) -> np.ndarray:
    texts = [norm_text(t) for t in texts]
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)


def score_against_aims_chunks(paper_embs: np.ndarray, aims_embs: np.ndarray, topk: int = 3) -> Dict[str, np.ndarray]:
    """
    Returns:
    - score_max: max similarity over aims chunks
    - score_mean: mean similarity over aims chunks
    - score_topk_mean: mean of top-k similarities (k=min(topk, M))
    """
    S = cosine_similarity(paper_embs, aims_embs)  # (N, M)
    score_max = S.max(axis=1)
    score_mean = S.mean(axis=1)

    k = min(topk, S.shape[1])
    topk_vals = np.partition(S, -k, axis=1)[:, -k:]
    score_topk_mean = topk_vals.mean(axis=1)

    return {
        "score_max": score_max,
        "score_mean": score_mean,
        "score_topk_mean": score_topk_mean,
    }


# ---------------------------
# Analysis + plots
# ---------------------------
def analyze_and_plot(df: pd.DataFrame, score_col: str, journal_slug: str):
    ensure_dirs()

    # Histogram
    plt.figure(figsize=(8, 5))
    plt.hist(df[score_col].dropna(), bins=30, edgecolor="black")
    plt.title(f"Distribution of alignment scores ({score_col})")
    plt.xlabel("Cosine similarity to Aims & Scope (chunked)")
    plt.ylabel("Number of papers")
    fn = os.path.join(PLOTS_DIR, f"{journal_slug}_{score_col}_hist.png")
    plt.savefig(fn, dpi=150)
    plt.close()
    print("Saved histogram:", fn)

    # Trend over years
    if "year" in df.columns and df["year"].notna().any():
        yearly = df.groupby("year")[score_col].mean().reset_index()
        plt.figure(figsize=(8, 5))
        plt.plot(yearly["year"], yearly[score_col], marker="o")
        plt.title(f"Mean alignment by year ({score_col})")
        plt.xlabel("Year")
        plt.ylabel("Mean alignment score")
        fn = os.path.join(PLOTS_DIR, f"{journal_slug}_{score_col}_by_year.png")
        plt.savefig(fn, dpi=150)
        plt.close()
        print("Saved yearly trend:", fn)

    # Top/bottom samples
    cols = ["title", "year", "venue", score_col, "url"]
    topk = df.nlargest(10, score_col)[cols]
    botk = df.nsmallest(10, score_col)[cols]
    topk.to_csv(os.path.join(PLOTS_DIR, f"{journal_slug}_{score_col}_top10.csv"), index=False)
    botk.to_csv(os.path.join(PLOTS_DIR, f"{journal_slug}_{score_col}_bottom10.csv"), index=False)
    print("Saved top10/bottom10 CSVs.")


def print_year_counts(df: pd.DataFrame):
    if "year" not in df.columns or df["year"].isna().all():
        return
    counts = df.groupby("year").size().reset_index(name="papers")
    print("\nPapers per year (after filtering):")
    print(counts.to_string(index=False))


# ---------------------------
# Main
# ---------------------------
def main():
    ensure_dirs()
    journal_slug = slugify(JOURNAL_NAME)

    raw_cache = os.path.join(DATA_DIR, f"{journal_slug}_{START_YEAR}_{END_YEAR}_raw_candidates.parquet")
    filtered_cache = os.path.join(DATA_DIR, f"{journal_slug}_{START_YEAR}_{END_YEAR}_filtered.parquet")
    scored_out = os.path.join(DATA_DIR, f"{journal_slug}_{START_YEAR}_{END_YEAR}_scored.csv")

    # Step 0: load or collect raw candidates
    if os.path.exists(raw_cache):
        print("Loading cached RAW candidates:", raw_cache)
        raw_df = pd.read_parquet(raw_cache)
    else:
        print("Collecting RAW candidates from Semantic Scholar...")
        raw_df = collect_raw_candidates(JOURNAL_NAME, START_YEAR, END_YEAR, MAX_PER_YEAR)
        raw_df.to_parquet(raw_cache, index=False)
        print("Saved RAW candidates:", raw_cache)

    print(f"\nRAW candidates: {len(raw_df)}")

    # Step 1: filter to venue + abstracts + non-editorial-like items
    if os.path.exists(filtered_cache):
        print("Loading cached FILTERED corpus:", filtered_cache)
        df = pd.read_parquet(filtered_cache)
        filter_stats = {}
    else:
        df, filter_stats = filter_to_journal_and_articles(raw_df, JOURNAL_NAME)
        df.to_parquet(filtered_cache, index=False)
        print("Saved FILTERED corpus:", filtered_cache)

    print(f"\nFILTERED corpus: {len(df)}")
    if filter_stats:
        print("\nFilter retention rates:")
        for k, v in filter_stats.items():
            print(f"- {k}: {v:.3f}")

    print_year_counts(df)

    if len(df) == 0:
        print("\nNo papers left after filtering. This usually means:")
        print("- Semantic Scholar 'venue' naming differs from JOURNAL_NAME, or")
        print("- Search endpoint isn't returning venue-matching records.")
        print("\nTry inspecting raw_df['venue'].value_counts().head(20) to find the exact venue string.")
        return

    # Step 2: get aims & scope
    global AIMS_SCOPE_TEXT
    if (not AIMS_SCOPE_TEXT or AIMS_SCOPE_TEXT.strip() == "") and AIMS_SCOPE_URL:
        print("Fetching Aims & Scope from URL...")
        try:
            AIMS_SCOPE_TEXT = fetch_url_text(AIMS_SCOPE_URL)
        except Exception as e:
            print("Failed to fetch Aims & Scope:", e)

    if not AIMS_SCOPE_TEXT or AIMS_SCOPE_TEXT.strip() == "":
        print("AIMS_SCOPE_TEXT is empty. Paste it into the config or provide AIMS_SCOPE_URL.")
        return

    aims_clean = clean_aims_text(AIMS_SCOPE_TEXT)
    aims_chunks = chunk_aims_text(aims_clean)
    print(f"\nAims & Scope chunks: {len(aims_chunks)}")
    for i, c in enumerate(aims_chunks[:5], 1):
        print(f"  chunk {i}: {c[:90]}{'...' if len(c) > 90 else ''}")

    # Step 3: embeddings
    model = build_embedding_model(EMBEDDING_MODEL)

    print("\nEmbedding Aims & Scope chunks...")
    aims_embs = embed_texts(model, aims_chunks, batch_size=EMBED_BATCH_SIZE)

    print("Embedding papers (title + abstract)...")
    paper_embs = embed_texts(model, df["text"].tolist(), batch_size=EMBED_BATCH_SIZE)

    # Step 4: scoring
    scores = score_against_aims_chunks(paper_embs, aims_embs, topk=TOPK_FOR_TOPK_MEAN)
    df["alignment_score_max"] = scores["score_max"]
    df["alignment_score_mean"] = scores["score_mean"]
    df["alignment_score_topk_mean"] = scores["score_topk_mean"]

    # Save scored
    df.to_csv(scored_out, index=False)
    print("\nSaved scored corpus:", scored_out)

    # Step 5: plots + top/bottom
    analyze_and_plot(df, "alignment_score_max", journal_slug)
    analyze_and_plot(df, "alignment_score_topk_mean", journal_slug)

    print("\nDone. Check data/ for CSVs and plots/ for figures + top/bottom samples.")


if __name__ == "__main__":
    main()
