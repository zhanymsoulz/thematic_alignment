import os
import re
import requests
import pandas as pd
import mainstructure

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