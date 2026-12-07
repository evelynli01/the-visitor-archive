
import pandas as pd
from pathlib import Path

data_folder = Path(__file__).parent / "data"

# Load the original dataset
df = pd.read_csv(data_folder / "museum_reviews.csv")

# Select the columns needed for the application
df = df[
    [
        "Museum Name",
        "Translated",
        "review rating",
        "Assigned Topic Label",
        "Sentiment",
        "review link",
        "Sentiment Score",
        "Original review text",
        "Translated True or False",
    ]
].copy()

# Rename columns for easier use in Python
df.columns = [
    "museum_name",
    "review_text",
    "rating",
    "topic",
    "sentiment",
    "review_link",
    "sentiment_score",
    "original_review_text",
    "was_translated",
]

# Remove missing or empty review text
df = df.dropna(subset=["review_text"])
df = df[df["review_text"].str.strip() != ""]

# Remove duplicate review text
df = df.drop_duplicates(subset=["museum_name", "review_text"])

# Review links are stable identifiers for the interactive evidence subsets.
if not df["review_link"].str.startswith("https://www.google.com/maps/reviews/", na=False).all():
    raise ValueError("Invalid Google review link in the prepared dataset.")
if not df["review_link"].is_unique:
    raise ValueError("Duplicate review identifiers in the prepared dataset.")

# Save the prepared dataset
output_path = data_folder / "museum_reviews_clean.csv"
df.to_csv(output_path, index=False)

print(f"Original rows: {len(df)}")
print(f"Saved to: {output_path}")
