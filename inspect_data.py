
import pandas as pd
from pathlib import Path

# Find the CSV file inside the data folder
data_folder = Path(__file__).parent / "data"
csv_files = list(data_folder.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV file found in the data folder.")

file_path = csv_files[0]

print("Loading:", file_path.name)

# Read the CSV dataset
df = pd.read_csv(file_path)

print("\nDataset shape (rows, columns):")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head().to_string())

print("\nMissing values:")
print(df.isnull().sum())
