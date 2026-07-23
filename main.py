import pandas as pd
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("dataset.csv")

# -----------------------------
# Combine Subject + Body
# -----------------------------
df["Text"] = df["Subject"] + " " + df["Body"]

# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

df["Text"] = df["Text"].apply(clean_text)

# -----------------------------
# Features & Labels
# -----------------------------
X = df["Text"]
y = df["Category"]

# -----------------------------
# TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# -----------------------------
# Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# -----------------------------
# Train Model
# -----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
predictions = model.predict(X_test)

print("=" * 50)
print("Accuracy:", accuracy_score(y_test, predictions))
print("=" * 50)

print("\nClassification Report\n")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, predictions))

# -----------------------------
# Predict New Tickets
# -----------------------------
new_tickets = [
    "Payment deducted but order not received",
    "Unable to login after password reset",
    "Need leave for tomorrow",
    "Share company holiday calendar",
    "Website is showing internal server error"
]

print("\n" + "=" * 50)
print("Predictions")
print("=" * 50)

for ticket in new_tickets:

    cleaned = clean_text(ticket)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    confidence = model.predict_proba(vector).max()

    if confidence < 0.60:
        review = "YES"
    else:
        review = "NO"

    if prediction == "Technical":
        priority = "High"
    elif prediction == "Billing":
        priority = "Medium"
    else:
        priority = "Low"

    print("\nTicket :", ticket)
    print("Category :", prediction)
    print("Confidence :", round(confidence * 100, 2), "%")
    print("Human Review :", review)
    print("Priority :", priority)