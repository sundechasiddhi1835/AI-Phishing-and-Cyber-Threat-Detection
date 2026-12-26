
import os
import csv

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "raw",
    "sms_dataset", "SMSSpamCollection"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sms_spam_clean.csv")


def prepare_dataset():

    if not os.path.exists(INPUT_FILE):
        print("ERROR: Original dataset not found.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    records = []
    seen = set()

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:
            parts = line.rstrip("\r\n").split("\t", 1)

            if len(parts) != 2:
                continue

            original_label, message = parts
            message = message.strip()

            if not message:
                continue

            if original_label == "ham":
                category = "Legitimate"
            elif original_label == "spam":
                category = "Spam"
            else:
                continue

            record = (message, category)

            if record not in seen:
                records.append(record)
                seen.add(record)

    with open(
        OUTPUT_FILE, "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["message", "label"])
        writer.writerows(records)

    spam_count = sum(1 for _, label in records if label == "Spam")
    legitimate_count = sum(
        1 for _, label in records if label == "Legitimate"
    )

    print("\nSMS DATASET PREPARATION COMPLETED")
    print("---------------------------------")
    print("Total unique records:", len(records))
    print("Spam messages:", spam_count)
    print("Legitimate messages:", legitimate_count)
    print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_dataset()
