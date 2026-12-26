
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# Project paths
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "phishing_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


# Training dataset
training_texts = [
    # Phishing messages
    "Your bank account is suspended verify your password immediately",
    "Click here to claim your free prize now",
    "Urgent update your account details to avoid closure",
    "Your payment failed confirm your card information",
    "You have won a lottery claim your reward",
    "Verify your account immediately using this link",
    "http://secure-login-account-verify.example.com",
    "http://free-prize-claim.example.com",
    "http://bank-security-update.example.com",
    "Enter your password to unlock your account",
    "Your package is held pay a small delivery fee",
    "Confirm your identity to prevent account suspension",
    "http://paypal-login-security.example.com",
    "Download this attachment to receive your refund",
    "Your email account will be deleted verify now",

    # Legitimate messages
    "Your monthly bank statement is now available",
    "Thank you for shopping with us your order is confirmed",
    "Your appointment is scheduled for tomorrow",
    "Please find the meeting notes attached",
    "Your password was changed successfully",
    "The college examination timetable is available",
    "http://www.example.com",
    "Your electricity bill is ready for payment",
    "Your package has been delivered successfully",
    "Thank you for contacting our customer support team",
    "The project meeting will begin at ten in the morning",
    "Your registration has been completed successfully",
    "Please review the attached project report",
    "Your monthly subscription renewal is confirmed",
    "Welcome to our official customer portal"
]

labels = ["Phishing"] * 15 + ["Legitimate"] * 15


# Build and train the model
def train_model():

    print("Starting machine learning training...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    model.fit(training_texts, labels)

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    print("Model trained successfully!")
    print("Model saved at:", MODEL_PATH)


# Load the trained model
def load_model():

    if not os.path.exists(MODEL_PATH):
        train_model()

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    return model


# Predict phishing or legitimate
def predict_threat(text):

    model = load_model()

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]

    confidence = max(probabilities) * 100

    return {
        "prediction": prediction,
        "confidence": round(float(confidence), 2)
    }


# Test both types of messages
if __name__ == "__main__":

    train_model()

    test_messages = [
        "Your account is suspended. Verify your password immediately.",
        "Your college examination timetable is now available."
    ]

    print("\nTesting the trained model...")

    for message in test_messages:

        result = predict_threat(message)

        print("\nTest message:", message)
        print("Prediction:", result["prediction"])
        print("Confidence:", result["confidence"], "%")
