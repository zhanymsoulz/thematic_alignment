import os
import pandas as pd
import matplotlib.pyplot as plt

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
