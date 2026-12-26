
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "raw", "Phishing_Email.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "email_clean.csv"
)

print("Loading original email dataset...")

df = pd.read_csv(
    INPUT_FILE,
    usecols=["Email Text", "Email Type"]
)

print("Original records:", len(df))

# Remove missing email text
df = df.dropna(subset=["Email Text"])

# Remove leading and trailing spaces
df["Email Text"] = df["Email Text"].astype(str).str.strip()

# Remove blank email messages
df = df[df["Email Text"] != ""]

# Remove placeholder email messages
df = df[df["Email Text"].str.lower() != "empty"]

# Keep only the expected labels
df = df[df["Email Type"].isin(["Safe Email", "Phishing Email"])]

# Remove duplicate email messages
df = df.drop_duplicates(subset=["Email Text"], keep="first")

# Convert labels into standard format
df["Email Type"] = df["Email Type"].map({
    "Safe Email": "Legitimate",
    "Phishing Email": "Phishing"
})

# Rename columns
df = df.rename(columns={
    "Email Text": "email_text",
    "Email Type": "label"
})

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\nEMAIL DATASET CLEANING COMPLETED")
print("Final clean records:", len(df))
print("\nFinal label counts:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate emails:", df["email_text"].duplicated().sum())

print("\nSaved file:", OUTPUT_FILE)
