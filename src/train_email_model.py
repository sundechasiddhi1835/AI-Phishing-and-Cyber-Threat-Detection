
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
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FILE = os.path.join(
    BASE_DIR, "data", "processed", "email_clean.csv"
)

MODEL_FILE = os.path.join(
    BASE_DIR, "models", "email_phishing_model.pkl"
)

print("Loading cleaned email dataset...")

df = pd.read_csv(DATA_FILE)

X = df["email_text"].astype(str)
y = df["label"]

print("Total emails:", len(df))
print("\nLabel distribution:")
print(y.value_counts())

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))

print("\nConverting emails into numerical features...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.98,
    stop_words="english",
    sublinear_tf=True,
    dtype=np.float32
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Features created:", X_train_tfidf.shape[1])

print("\nTraining email phishing detection model...")

model = SGDClassifier(
    loss="log_loss",
    max_iter=1000,
    tol=1e-3,
    alpha=0.00001,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nEvaluating model...")

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\nEMAIL MODEL ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

print("CONFUSION MATRIX:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["Legitimate", "Phishing"]
))

print("\nSaving trained model...")

with open(MODEL_FILE, "wb") as file:
    pickle.dump(
        {
            "vectorizer": vectorizer,
            "model": model
        },
        file
    )

print("\nEMAIL MODEL TRAINED SUCCESSFULLY!")
print("Saved location:", MODEL_FILE)
