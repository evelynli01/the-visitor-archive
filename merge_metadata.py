import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Load datasets
reviews = pd.read_csv(DATA_DIR / "museum_reviews_clean.csv")
metadata = pd.read_csv(DATA_DIR / "museum_metadata.csv")

# Merge museum information into visitor reviews
merged = reviews.merge(
    metadata,
    on="museum_name",
    how="left",
    validate="many_to_one"
)

# Verify that no reviews were lost or duplicated
assert len(merged) == len(reviews), "Review count mismatch!"

# Verify that all metadata fields are populated
columns = ["museum_type", "country", "region"]

if merged[columns].isna().any().any():
    raise ValueError("Missing museum metadata detected.")

# Save enriched dataset
output_path = DATA_DIR / "museum_reviews_enriched.csv"
merged.to_csv(output_path, index=False)

# Display results
print("Original cleaned reviews:", len(reviews))
print("Enriched reviews:", len(merged))
print("Unique museums:", merged["museum_name"].nunique())

print("\nReviews by museum type:")
print(merged["museum_type"].value_counts())

print("\nReviews by region:")
print(merged["region"].value_counts())

print("\nMissing metadata:")
print(merged[columns].isna().sum())

print("\nSaved to:", output_path)