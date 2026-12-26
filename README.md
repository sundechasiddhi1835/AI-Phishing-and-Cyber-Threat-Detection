# CYBER SENTINEL
## AI-Powered Cyber Threat Intelligence Platform

Cyber Sentinel is a machine-learning-based security analysis platform designed to identify potentially suspicious URLs, phishing emails, and spam SMS messages.

The application combines machine learning, a Flask web interface, and an SQLite database to provide threat classification, scan history, analytics, and downloadable reports.

---

## 1. Project Objectives

- Detect potentially phishing URLs.
- Identify phishing emails using machine learning.
- Classify SMS messages as Spam or Legitimate.
- Maintain a database of previous scans.
- Display scan statistics and analytics.
- Evaluate trained models using standard performance metrics.
- Generate downloadable CSV scan reports.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Web application framework |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| HashingVectorizer | URL feature extraction |
| SQLite | Scan history database |
| HTML | Dashboard structure |
| CSS | Dashboard styling |
| JavaScript | Dashboard interactions |
| Matplotlib | Data visualization |

## 3. Machine Learning Models

### URL Phishing Detection
- Character-level URL feature extraction.
- HashingVectorizer.
- SGDClassifier with log-loss.
- Classifies URLs as Legitimate or Phishing.

### Email Phishing Detection
- Text preprocessing and feature extraction.
- TF-IDF vectorization.
- SGDClassifier with log-loss.
- Classifies emails as Legitimate or Phishing.
- Uses a validation-selected decision threshold.

### SMS Spam Detection
- Text preprocessing.
- TF-IDF feature extraction.
- Logistic Regression.
- Classifies SMS messages as Spam or Legitimate.

## 4. Dataset Information

The project uses three separate datasets.

### SMS Dataset
- Dataset: UCI SMS Spam Collection.
- Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Cleaned records: 5,160.
- Legitimate messages: 4,518.
- Spam messages: 642.

### URL Dataset
- Dataset: PhiUSIIL Phishing URL Dataset.
- Source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- Cleaned records: 235,370.
- Legitimate URLs: 134,850.
- Phishing URLs: 100,520.

### Email Dataset
- Dataset: Phishing Email Dataset.
- Source: https://huggingface.co/datasets/zefang-liu/phishing-email-dataset
- Cleaned records: 17,521.
- Legitimate emails: 10,978.
- Phishing emails: 6,543.

Dataset licensing and redistribution conditions should be checked against the original dataset providers before redistributing the datasets.

## 5. Model Evaluation Results

The following results were obtained using held-out test datasets.

| Model | Accuracy | Test Records |
|---|---:|---:|
| URL Phishing Detection | 99.35% | 47,074 |
| Email Phishing Detection | 97.91% | 2,629 |
| SMS Spam Detection | 98.06% | 1,032 |

Evaluation includes:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These results represent performance on the selected test datasets. They do not guarantee equivalent performance on previously unseen real-world threats.

## 6. Main Application Features

### Security Dashboard
Displays total scans, phishing detections, spam detections, and legitimate results.

### Threat Scanner
Accepts URLs, email messages, and SMS messages for classification.

### AI Models
Displays information about the three trained machine learning models.

### Model Evaluation
Displays test-set performance metrics and confusion matrices.

### Security Analytics
Displays scan distribution, prediction distribution, and daily scan activity.

### Scan History
Stores and displays previous scan records using SQLite.

### CSV Report
Allows users to download saved scan records in CSV format for further analysis.

## 7. Project Structure

```text
AI_Phishing_Threat_Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── url_phishing_model.pkl
│   ├── email_phishing_model_v2.pkl
│   └── sms_spam_model.pkl
│
├── notebooks/
│
├── src/
│   ├── train_url_model.py
│   ├── train_email_model.py
│   ├── train_email_model_v2.py
│   └── train_sms_model.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   └── js/
│
├── reports/
│   └── model_evaluation.json
│
├── database/
│   └── phishing_scans.db
│
├── database.py
├── main.py
└── README.md