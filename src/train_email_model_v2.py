
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(
    BASE_DIR, "data", "processed", "email_clean.csv"
)

MODEL_FILE = os.path.join(
    BASE_DIR, "models", "email_phishing_model_v2.pkl"
)

MAX_TEXT_LENGTH = 20000

print("Loading cleaned email dataset...")

df = pd.read_csv(DATA_FILE)

df = df.dropna(subset=["email_text", "label"])

X = df["email_text"].astype(str).str.slice(0, MAX_TEXT_LENGTH)
y = df["label"]

print("Total emails:", len(df))
print("\nLabel distribution:")
print(y.value_counts())

print("\nCreating training, validation and test sets...")

# First reserve 15% for final testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# Split remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=(0.15 / 0.85),
    random_state=42,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.98,
    stop_words="english",
    sublinear_tf=True,
    dtype=np.float32
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("Features created:", X_train_tfidf.shape[1])

print("\nTraining Version 2 model...")

model = SGDClassifier(
    loss="log_loss",
    max_iter=1000,
    tol=1e-3,
    alpha=0.00001,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nSelecting decision threshold using validation data...")

phishing_index = list(model.classes_).index("Phishing")

val_probabilities = model.predict_proba(X_val_tfidf)[:, phishing_index]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probabilities,
    pos_label="Phishing"
)

# Select the threshold with the best F1 score,
# considering only thresholds with at least 90% recall.
valid_indices = np.where(recall[:-1] >= 0.90)[0]

if len(valid_indices) > 0:
    f1_scores = (
        2 * precision[valid_indices] * recall[valid_indices]
        / (precision[valid_indices] + recall[valid_indices] + 1e-10)
    )

    best_index = valid_indices[np.argmax(f1_scores)]
    best_threshold = float(thresholds[best_index])
else:
    best_threshold = 0.50

print("Selected phishing threshold:", round(best_threshold, 4))

print("\nPreparing final test evaluation...")

X_test_tfidf = vectorizer.transform(X_test)

test_probabilities = model.predict_proba(X_test_tfidf)[:, phishing_index]

predictions = np.where(
    test_probabilities >= best_threshold,
    "Phishing",
    "Legitimate"
)

accuracy = accuracy_score(y_test, predictions)

print("\nVERSION 2 TEST ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    labels=["Legitimate", "Phishing"],
    zero_division=0
))

print("CONFUSION MATRIX:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["Legitimate", "Phishing"]
))

print("\nSaving Version 2 model...")

with open(MODEL_FILE, "wb") as file:
    pickle.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
            "threshold": best_threshold,
            "max_text_length": MAX_TEXT_LENGTH
        },
        file
    )

print("\nVERSION 2 TRAINING COMPLETED!")
print("Saved location:", MODEL_FILE)
