
import os
import pandas as pd

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data", "raw", "url_dataset",
    "PHIUSIIL_Phishing_URL_Dataset.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "url_clean.csv"
)


def prepare_url_dataset():

    print("Loading original phishing URL dataset...")

    data = pd.read_csv(
        INPUT_FILE,
        usecols=["URL", "label"]
    )

    original_count = len(data)

    data["URL"] = data["URL"].astype(str).str.strip()

    data = data[
        (data["URL"] != "") &
        (data["URL"].str.lower() != "nan")
    ]

    data["label"] = pd.to_numeric(
        data["label"], errors="coerce"
    )

    data = data[data["label"].isin([0, 1])]

    data = data.drop_duplicates(
        subset=["URL"],
        keep="first"
    )

    data["label"] = data["label"].map({
        0: "Phishing",
        1: "Legitimate"
    })

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nURL DATASET PREPARATION COMPLETED")
    print("---------------------------------")
    print("Original records:", original_count)
    print("Clean records:", len(data))
    print("Removed records:", original_count - len(data))

    print("\nFinal label counts:")
    print(data["label"].value_counts())

    print("\nSaved file:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_url_dataset()
