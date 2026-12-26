
import os
import pickle
import sqlite3
import csv
import io
import json

from flask import Flask, render_template, request, jsonify, Response
from database import initialize_database


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATABASE_PATH = os.path.join(BASE_DIR, "database", "phishing_scans.db")
EVALUATION_PATH = os.path.join(BASE_DIR, "reports", "model_evaluation.json")

app = Flask(__name__)


# LOAD TRAINED MODELS
def load_pickle(filename):
    path = os.path.join(MODEL_DIR, filename)
    with open(path, "rb") as file:
        return pickle.load(file)


sms_model = load_pickle("sms_spam_model.pkl")
url_model = load_pickle("url_phishing_model.pkl")
email_bundle = load_pickle("email_phishing_model_v2.pkl")

email_vectorizer = email_bundle["vectorizer"]
email_model = email_bundle["model"]
email_threshold = float(email_bundle["threshold"])
email_max_length = int(email_bundle["max_text_length"])

initialize_database()


# BASIC THREAT INDICATOR ANALYSIS
def analyze_indicators(text, input_type):
    indicators = []
    content = text.lower()

    if input_type == "url":
        if content.startswith("http://"):
            indicators.append("URL uses unencrypted HTTP.")
        if "@" in content:
            indicators.append(
                "URL contains an @ symbol that may obscure its destination."
            )
        if "xn--" in content:
            indicators.append("URL contains internationalized domain encoding.")
        if len(content) > 100:
            indicators.append("URL is unusually long.")
        if content.count("-") >= 3:
            indicators.append("URL contains multiple hyphens.")
        if content.count(".") >= 5:
            indicators.append("URL contains an unusually high number of dots.")

    elif input_type in ["email", "sms"]:
        warning_phrases = [
            "urgent", "immediately", "account suspended",
            "account blocked", "verify your account", "act now",
            "limited time", "password", "login details",
            "click here", "click the link", "won a prize",
            "claim your reward", "bank account will be blocked"
        ]

        for phrase in warning_phrases:
            if phrase in content:
                indicators.append(
                    "Potential warning phrase detected: " + phrase
                )

        if "http://" in content or "https://" in content:
            indicators.append("Message contains a web link.")

        if "password" in content or "login details" in content:
            indicators.append(
                "Message refers to sensitive login information."
            )

    if not indicators:
        indicators.append(
            "No indicators from the current basic rule set were detected."
        )

    return indicators


# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# THREAT ANALYSIS
@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json(silent=True) or {}
        text = str(data.get("text", "")).strip()
        input_type = str(data.get("type", "")).strip().lower()

        if not text:
            return jsonify({"error": "Please enter text to analyze."}), 400

        if input_type not in ["url", "email", "sms"]:
            return jsonify({
                "error": "Choose URL, Email or SMS analysis."
            }), 400

        if len(text) > 20000:
            return jsonify({
                "error": "Maximum input length is 20000 characters."
            }), 400

        if input_type == "url":
            probabilities = url_model.predict_proba([text])[0]
            classes = url_model.classes_
            prediction = str(url_model.predict([text])[0])

        elif input_type == "sms":
            probabilities = sms_model.predict_proba([text])[0]
            classes = sms_model.classes_
            prediction = str(sms_model.predict([text])[0])

        else:
            features = email_vectorizer.transform(
                [text[:email_max_length]]
            )
            probabilities = email_model.predict_proba(features)[0]
            classes = email_model.classes_

            phishing_index = list(classes).index("Phishing")
            phishing_probability = float(
                probabilities[phishing_index]
            )

            prediction = (
                "Phishing"
                if phishing_probability >= email_threshold
                else "Legitimate"
            )

        probability_values = {
            str(label): round(float(probability) * 100, 2)
            for label, probability in zip(classes, probabilities)
        }

        confidence = probability_values[prediction]
        indicators = analyze_indicators(text, input_type)

        with sqlite3.connect(DATABASE_PATH) as connection:
            connection.execute(
                """
                INSERT INTO scans
                (input_text, input_type, prediction, confidence)
                VALUES (?, ?, ?, ?)
                """,
                (text, input_type, prediction, confidence)
            )

        return jsonify({
            "input_type": input_type,
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": probability_values,
            "indicators": indicators,
            "message": "Analysis completed successfully."
        })

    except Exception:
        app.logger.exception("Analysis failed")
        return jsonify({
            "error": "Analysis failed. Please check the application logs."
        }), 500


# DASHBOARD STATISTICS
@app.route("/api/stats")
def stats():
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row

        total = connection.execute(
            "SELECT COUNT(*) FROM scans"
        ).fetchone()[0]

        phishing = connection.execute(
            "SELECT COUNT(*) FROM scans WHERE prediction = 'Phishing'"
        ).fetchone()[0]

        spam = connection.execute(
            "SELECT COUNT(*) FROM scans WHERE prediction = 'Spam'"
        ).fetchone()[0]

        legitimate = connection.execute(
            "SELECT COUNT(*) FROM scans WHERE prediction = 'Legitimate'"
        ).fetchone()[0]

        recent = connection.execute(
            """
            SELECT id, input_type, prediction, confidence, scanned_at
            FROM scans
            ORDER BY id DESC
            LIMIT 8
            """
        ).fetchall()

    return jsonify({
        "total_scans": total,
        "phishing_detected": phishing,
        "spam_detected": spam,
        "legitimate_results": legitimate,
        "recent_scans": [dict(row) for row in recent]
    })


# SECURITY ANALYTICS DATA
@app.route("/api/analytics")
def analytics():
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row

        total = connection.execute(
            "SELECT COUNT(*) FROM scans"
        ).fetchone()[0]

        type_rows = connection.execute(
            """
            SELECT input_type, COUNT(*) AS total
            FROM scans
            GROUP BY input_type
            """
        ).fetchall()

        prediction_rows = connection.execute(
            """
            SELECT prediction, COUNT(*) AS total
            FROM scans
            GROUP BY prediction
            """
        ).fetchall()

        daily_rows = connection.execute(
            """
            SELECT DATE(scanned_at) AS scan_date,
                   COUNT(*) AS total
            FROM scans
            WHERE DATE(scanned_at) >= DATE('now', '-6 days')
            GROUP BY DATE(scanned_at)
            ORDER BY scan_date
            """
        ).fetchall()

    return jsonify({
        "total_scans": total,
        "scan_types": {
            row["input_type"]: row["total"]
            for row in type_rows
        },
        "predictions": {
            row["prediction"]: row["total"]
            for row in prediction_rows
        },
        "daily_scans": [
            {
                "date": row["scan_date"],
                "total": row["total"]
            }
            for row in daily_rows
        ]
    })


# MODEL PERFORMANCE EVALUATION DATA
@app.route("/api/model-evaluation")
def model_evaluation():
    try:
        with open(EVALUATION_PATH, "r", encoding="utf-8-sig") as file:
            evaluation_data = json.load(file)

        return jsonify(evaluation_data)

    except FileNotFoundError:
        app.logger.exception("Evaluation file not found")
        return jsonify({
            "error": "Model evaluation file was not found."
        }), 404

    except Exception:
        app.logger.exception("Unable to load model evaluation")
        return jsonify({
            "error": "Unable to load model evaluation data."
        }), 500


# DOWNLOAD COMPLETE SCAN HISTORY AS CSV
@app.route("/download-report")
def download_report():
    try:
        output = io.StringIO(newline="")
        writer = csv.writer(output)

        writer.writerow([
            "Scan ID",
            "Input Type",
            "Scanned Text",
            "Prediction",
            "Confidence (%)",
            "Date and Time"
        ])

        with sqlite3.connect(DATABASE_PATH) as connection:
            rows = connection.execute(
                """
                SELECT id, input_type, input_text,
                       prediction, confidence, scanned_at
                FROM scans
                ORDER BY id DESC
                """
            ).fetchall()

        for row in rows:
            scanned_text = str(row[2] or "")

            if scanned_text.startswith(("=", "+", "-", "@", "\t", "\r")):
                scanned_text = "'" + scanned_text

            writer.writerow([
                row[0],
                row[1],
                scanned_text,
                row[3],
                row[4],
                row[5]
            ])

        csv_content = "\ufeff" + output.getvalue()
        output.close()

        return Response(
            csv_content,
            mimetype="text/csv",
            headers={
                "Content-Disposition":
                    "attachment; filename=cyber_sentinel_scan_report.csv"
            }
        )

    except Exception:
        app.logger.exception("Report download failed")
        return jsonify({
            "error": "Unable to generate the scan report."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
