
"""Discover visitor review themes using TF-IDF + K-Means."""

from pathlib import Path
import json
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Use the full enriched dataset
source = DATA_DIR / "museum_reviews_enriched.csv"

if not source.exists():
    raise FileNotFoundError(f"Missing file: {source}")

# Load and validate the dataset
df = pd.read_csv(source).fillna("")
df = df[df["review_text"].astype(str).str.strip().ne("")].copy()

N_CLUSTERS = 5

if len(df) < N_CLUSTERS:
    raise ValueError("Not enough reviews for clustering.")

print(f"Training on {len(df)} reviews")
print(f"Museums: {df['museum_name'].nunique()}")
print(f"Museum types: {df['museum_type'].nunique()}")
print(f"Regions: {df['region'].nunique()}")

# Convert review text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    min_df=2,
    max_df=0.85,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df["review_text"].astype(str))

# Train K-Means clustering model
model = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

df["cluster"] = model.fit_predict(X)

# Examine discovered themes
terms = vectorizer.get_feature_names_out()
report = []

for cluster_id in range(N_CLUSTERS):
    group = df[df["cluster"] == cluster_id]

    top_indices = (
        model.cluster_centers_[cluster_id]
        .argsort()[::-1][:15]
    )

    keywords = [str(terms[i]) for i in top_indices]

    # Select representative reviews closest to the cluster center
    positions = (df["cluster"].to_numpy() == cluster_id).nonzero()[0]
    distances = model.transform(X[positions])[:, cluster_id]
    closest = positions[distances.argsort()[:5]]

    examples = (
        df.iloc[closest]["review_text"]
        .astype(str)
        .tolist()
    )

    percentage = round(len(group) / len(df) * 100, 2)

    report.append({
        "cluster": cluster_id,
        "count": int(len(group)),
        "percentage": percentage,
        "keywords": keywords,
        "examples": examples
    })

    print(
        f"\nCLUSTER {cluster_id} — "
        f"{len(group)} reviews ({percentage}%)"
    )

    print("Keywords:", ", ".join(keywords))

    for example in examples:
        print(" -", example.replace("\n", " ")[:250])

# Save clustered reviews with all museum metadata
output = DATA_DIR / "museum_reviews_clustered.csv"
df.to_csv(output, index=False)

# Save cluster analysis report
report_path = DATA_DIR / "cluster_report.json"

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(f"\nSaved: {output.name} and {report_path.name}")
print(f"Total clustered reviews: {len(df)}")
print("Note: clusters represent review themes, not automatically complaints.")
