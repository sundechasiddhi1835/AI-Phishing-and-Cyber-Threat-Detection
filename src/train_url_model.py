
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_FILE = os.path.join(
    BASE_DIR, "data", "processed", "url_clean.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILE = os.path.join(MODEL_DIR, "url_phishing_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


def train_url_model():

    print("Loading cleaned URL dataset...")

    data = pd.read_csv(DATA_FILE)

    X = data["URL"].astype(str)
    y = data["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    model = Pipeline([
        (
            "vectorizer",
            HashingVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                n_features=2**18,
                alternate_sign=False,
                norm="l2",
                lowercase=True,
                dtype=np.float32
            )
        ),
        (
            "classifier",
            SGDClassifier(
                loss="log_loss",
                max_iter=15,
                tol=0.001,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    print("\nTraining URL phishing detection model...")
    print("Please wait. This may take some time.")

    model.fit(X_train, y_train)

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nURL MODEL EVALUATION")
    print("--------------------")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=["Legitimate", "Phishing"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=["Legitimate", "Phishing"]
        )
    )

    with open(MODEL_FILE, "wb") as file:
        pickle.dump(model, file)

    print("\nURL MODEL TRAINED AND SAVED SUCCESSFULLY!")
    print("Model location:", MODEL_FILE)


if __name__ == "__main__":
    train_url_model()
