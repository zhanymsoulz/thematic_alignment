"""
P7: Analyzing Thematic Alignment in Scientific Journals (PubMed version)

Pipeline:
1) Collect article abstracts for a specific JOURNAL_NAME from PubMed (E-utilities)
2) Embed Aims & Scope + abstracts with sentence-transformers
3) Compute cosine similarity alignment scores
4) Save scored CSV + plots

Notes:
- PubMed is typically cleaner for journal-based retrieval than Semantic Scholar paper/search.
- You MUST set PM_EMAIL in your .env (NCBI requires an email).
  Optional: PM_API_KEY to increase rate limits.
- Caching is experiment-safe (depends on source + journal + years + aims hash).
"""

import os
import re
import time
import hashlib
import xml.etree.ElementTree as ET
from typing import List, Optional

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
DATA_SOURCE = "pubmed"
DATA_DIR = "data"
PLOTS_DIR = "plots"

JOURNAL_NAME = "npj systems biology and applications"
START_YEAR = 2018
END_YEAR = 2023

# Aims & Scope: paste manually (OK to hardcode)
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

AIMS_SCOPE_URL: Optional[str] = None  # optional

# Embedding model
EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBED_BATCH_SIZE = 32

# PubMed (NCBI E-utilities)
PM_EMAIL = os.getenv("PM_EMAIL", "")
PM_API_KEY = os.getenv("PM_API_KEY", None)
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


# ---------------------------
# Utilities
# ---------------------------
def slugify(s: str) -> str:
    return re.sub(r"\W+", "_", (s or "")).strip("_").lower()


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)


def clean_text(s: Optional[str]) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def make_cache_file(source: str, journal: str, start_year: int, end_year: int, aims_text: str) -> str:
    aims_hash = hashlib.md5(clean_text(aims_text).encode("utf-8")).hexdigest()[:10]
    base = f"{source}|{journal}|{start_year}|{end_year}|{aims_hash}"
    h = hashlib.md5(base.encode("utf-8")).hexdigest()[:10]
    safe = slugify(journal)[:60]
    return os.path.join(DATA_DIR, f"{source}_{safe}_{start_year}_{end_year}_{h}.parquet")


# ---------------------------
# PubMed collection
# ---------------------------
def pubmed_esearch(term: str, retmax: int = 5000) -> List[str]:
    params = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": retmax,
        "email": PM_EMAIL,
    }
    if PM_API_KEY:
        params["api_key"] = PM_API_KEY

    r = requests.get(f"{EUTILS_BASE}/esearch.fcgi", params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    return data.get("esearchresult", {}).get("idlist", [])


def pubmed_efetch(pmids: List[str]) -> str:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "email": PM_EMAIL,
    }
    if PM_API_KEY:
        params["api_key"] = PM_API_KEY

    r = requests.get(f"{EUTILS_BASE}/efetch.fcgi", params=params, timeout=60)
    r.raise_for_status()
    return r.text


def parse_pubmed_xml(xml_text: str) -> List[dict]:
    root = ET.fromstring(xml_text)
    out = []

    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//MedlineCitation/PMID") or "").strip()
        title = clean_text(article.findtext(".//Article/ArticleTitle") or "")

        abs_nodes = article.findall(".//Article/Abstract/AbstractText")
        abstract = clean_text(" ".join(["".join(n.itertext()).strip() for n in abs_nodes]))

        # Year extraction
        year = None
        y1 = article.findtext(".//JournalIssue/PubDate/Year")
        if y1 and y1.isdigit():
            year = int(y1)
        else:
            medline_date = clean_text(article.findtext(".//JournalIssue/PubDate/MedlineDate") or "")
            m = re.search(r"(19|20)\d{2}", medline_date)
            if m:
                year = int(m.group(0))
            else:
                y2 = article.findtext(".//Article/ArticleDate/Year")
                if y2 and y2.isdigit():
                    year = int(y2)

        journal = clean_text(article.findtext(".//Journal/Title") or "")

        doi = None
        for aid in article.findall(".//ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi":
                doi = clean_text(aid.text or "")
                break

        if not abstract:
            continue

        out.append(
            {
                "paperId": pmid,
                "title": title,
                "abstract": abstract,
                "year": year,
                "venue": journal,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "doi": doi,
            }
        )

    return out


def collect_journal_abstracts_pubmed(journal_name: str, start_year: int, end_year: int, max_results: int = 5000) -> pd.DataFrame:
    if not PM_EMAIL:
        raise RuntimeError("Set PM_EMAIL in your .env for PubMed E-utilities requests.")

    # Try journal title field; if low recall, switch to OR [ta] (title abbreviation)
    term = f'("{journal_name}"[jour] OR "{journal_name}"[ta]) AND ("{start_year}"[dp] : "{end_year}"[dp])'
    print("PubMed esearch term:", term)

    pmids = pubmed_esearch(term=term, retmax=max_results)
    print(f"PubMed found {len(pmids)} records (before abstract filtering).")

    records = []
    batch_size = 200
    for i in tqdm(range(0, len(pmids), batch_size), desc="PubMed efetch"):
        batch = pmids[i : i + batch_size]
        xml_text = pubmed_efetch(batch)
        records.extend(parse_pubmed_xml(xml_text))
        time.sleep(0.12)  # be polite; increase if no API key

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["paperId"]).reset_index(drop=True)
        df = df[(df["year"].fillna(0) >= start_year) & (df["year"].fillna(0) <= end_year)].copy()

    return df


# ---------------------------
# Embeddings + scoring
# ---------------------------
def build_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def embed_texts(model: SentenceTransformer, texts: List[str], batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    texts = [clean_text(t) for t in texts]
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)


def compute_alignment_scores(embeddings: np.ndarray, aims_emb: np.ndarray) -> np.ndarray:
    if aims_emb.ndim == 1:
        aims_emb = aims_emb.reshape(1, -1)
    return cosine_similarity(embeddings, aims_emb).reshape(-1)


# ---------------------------
# Visuals
# ---------------------------
def analyze_and_plot(df: pd.DataFrame, score_col: str = "alignment_score"):
    # Histogram
    plt.figure(figsize=(8, 5))
    plt.hist(df[score_col].dropna(), bins=30, edgecolor="black")
    plt.title("Distribution of alignment scores")
    plt.xlabel("Cosine similarity to Aims & Scope")
    plt.ylabel("Number of papers")
    fn = os.path.join(PLOTS_DIR, f"{slugify(JOURNAL_NAME)}_alignment_histogram.png")
    plt.savefig(fn, dpi=150)
    plt.close()
    print("Saved histogram to", fn)

    # Trend by year
    if "year" in df.columns and df["year"].notna().any():
        yearly = df.groupby("year")[score_col].mean().reset_index()
        plt.figure(figsize=(8, 5))
        plt.plot(yearly["year"], yearly[score_col], marker="o")
        plt.title("Mean alignment score by year")
        plt.xlabel("Year")
        plt.ylabel("Mean alignment score")
        fn = os.path.join(PLOTS_DIR, f"{slugify(JOURNAL_NAME)}_alignment_by_year.png")
        plt.savefig(fn, dpi=150)
        plt.close()
        print("Saved yearly trend to", fn)

    # Top/bottom CSVs
    topk = df.nlargest(10, score_col)[["title", "year", score_col, "url"]]
    botk = df.nsmallest(10, score_col)[["title", "year", score_col, "url"]]
    topk.to_csv(os.path.join(PLOTS_DIR, f"{slugify(JOURNAL_NAME)}_top10.csv"), index=False)
    botk.to_csv(os.path.join(PLOTS_DIR, f"{slugify(JOURNAL_NAME)}_bottom10.csv"), index=False)
    print("Saved top10/bottom10 csvs")

import numpy as np
import pandas as pd

def run_drift_tests(df: pd.DataFrame, year_col: str = "year", score_col: str = "alignment_score"):
    """
    Drift test for thematic alignment over time.

    Data used:
      - year (integer)
      - alignment_score (float)

    Null hypothesis (H0):
      - No trend over time:
        (a) Spearman rho = 0 (no monotonic relationship), and/or
        (b) Linear regression slope = 0 (no linear trend)

    Returns:
      - results dict (Spearman + regression)
      - yearly summary df
    """
    # Keep only valid rows
    d = df[[year_col, score_col]].copy()
    d = d.dropna()
    d = d[(d[year_col].astype(str).str.match(r"^\d{4}$"))]  # keep real years
    d[year_col] = d[year_col].astype(int)
    d[score_col] = d[score_col].astype(float)

    if len(d) < 5:
        raise ValueError("Not enough rows with valid year+alignment_score to run drift tests.")

    # 1) Spearman correlation (robust, non-parametric)
    try:
        from scipy.stats import spearmanr
    except ImportError:
        raise ImportError("Install scipy: pip install scipy")

    rho, p_spear = spearmanr(d[year_col], d[score_col])

    # 2) Linear regression: alignment_score ~ year
    # Using scipy for slope + p-value (simple and report-friendly)
    from scipy.stats import linregress
    lr = linregress(d[year_col], d[score_col])
    slope = lr.slope
    intercept = lr.intercept
    r_value = lr.rvalue
    p_lr = lr.pvalue
    stderr = lr.stderr

    # 3) Yearly summary (for plots/report)
    yearly = (
        d.groupby(year_col)[score_col]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
        .sort_values(year_col)
    )

    results = {
        "n": len(d),
        "spearman_rho": float(rho),
        "spearman_pvalue": float(p_spear),
        "linreg_slope_per_year": float(slope),
        "linreg_intercept": float(intercept),
        "linreg_r": float(r_value),
        "linreg_pvalue": float(p_lr),
        "linreg_stderr": float(stderr),
    }

    return results, yearly


# ---------------------------
# Main
# ---------------------------
def main():
    ensure_dirs()

    global AIMS_SCOPE_TEXT
    if (not AIMS_SCOPE_TEXT or AIMS_SCOPE_TEXT.strip() == "") and AIMS_SCOPE_URL:
        print("Fetching Aims & Scope from URL (simple fetch, please verify manually)")
        r = requests.get(AIMS_SCOPE_URL, timeout=20)
        r.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", r.text)
        AIMS_SCOPE_TEXT = text[:2000]

    if not AIMS_SCOPE_TEXT or AIMS_SCOPE_TEXT.strip() == "":
        print("AIMS_SCOPE_TEXT is empty. Please paste aims & scope.")
        return

    cache_file = make_cache_file(DATA_SOURCE, JOURNAL_NAME, START_YEAR, END_YEAR, AIMS_SCOPE_TEXT)

    # Load or fetch
    if os.path.exists(cache_file):
        print("Loading cached corpus from", cache_file)
        df = pd.read_parquet(cache_file)
    else:
        print("Collecting articles from PubMed...")
        df = collect_journal_abstracts_pubmed(JOURNAL_NAME, START_YEAR, END_YEAR, max_results=5000)
        df.to_parquet(cache_file, index=False)
        print("Saved corpus to", cache_file)

    print(f"Corpus size: {len(df)} papers")
    if len(df) == 0:
        print("No papers retrieved. Try adjusting JOURNAL_NAME (often PubMed uses the journal abbreviation).")
        return

    # Embed + score
    model = build_embedding_model()
    aims_emb = embed_texts(model, [AIMS_SCOPE_TEXT])[0]
    emb = embed_texts(model, df["abstract"].tolist())
    df["alignment_score"] = compute_alignment_scores(emb, aims_emb)

    out_csv = os.path.join(DATA_DIR, f"{slugify(JOURNAL_NAME)}_scored.csv")
    df.to_csv(out_csv, index=False)
    print("Saved scored corpus to", out_csv)
    results, yearly_summary = run_drift_tests(df)

    print("\n=== Drift Test Results ===")
    for k, v in results.items():
        print(f"{k}: {v}")

    print("\n=== Yearly Summary (count/mean/median/std) ===")
    print(yearly_summary.to_string(index=False))

    # Optional: save summary for your report
    yearly_summary.to_csv(os.path.join("data", f"{slugify(JOURNAL_NAME)}_yearly_alignment_summary.csv"), index=False)


    analyze_and_plot(df)
    print("Done.")


if __name__ == "__main__":
    main()
