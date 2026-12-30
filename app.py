import os
import sqlite3
from datetime import datetime
import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
import ml_utils  # noqa: F401 - needed when unpickling PureTfidfVectorizer / PureMultinomialNB
from ml_utils import clean_text

app = Flask(__name__)
app.secret_key = "smart-spam-detector-local-secret-key"

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl")
DB_DIR = os.path.join(BASE_DIR, "database")
DB_PATH = os.path.join(DB_DIR, "spam_history.db")

# Global variables for the loaded ML model
model = None
vectorizer = None


def init_db():
    """Create the local SQLite database and predictions table if they don't exist."""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_content TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def load_ml_model():
    """Load the locally saved Naive Bayes model and TF-IDF vectorizer."""
    global model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            print("Machine learning model and vectorizer loaded successfully.")
        except Exception as e:
            print(f"Error loading model files: {e}")
            model = None
            vectorizer = None
    else:
        print("WARNING: Model files not found. Please run 'python train_model.py' first.")


def get_db_connection():
    """Helper to connect to SQLite and return rows as dictionaries."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# Initialize database and load ML model when the app starts
init_db()
load_ml_model()


@app.route("/")
def home():
    """Render the home page / dashboard."""
    model_ready = model is not None and vectorizer is not None
    return render_template("index.html", model_ready=model_ready)


def calibrate_probabilities(probabilities, temperature=1.8):
    """Soften extreme Naive Bayes probabilities so confidence reflects input strength."""
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    scaled_log = np.log(clipped) / temperature
    exp_vals = np.exp(scaled_log - np.max(scaled_log))
    return exp_vals / np.sum(exp_vals)


def analyze_email(email_text):
    """Clean, vectorize, and classify an email, returning (label, confidence, spam_prob)."""
    cleaned = clean_text(email_text)
    vectorized = vectorizer.transform([cleaned])

    pred_class = int(model.predict(vectorized)[0])
    raw_probs = model.predict_proba(vectorized)[0]
    probs = calibrate_probabilities(raw_probs)

    result_label = "SPAM" if pred_class == 1 else "NOT SPAM"
    confidence = round(float(probs[pred_class]) * 100, 2)
    spam_probability = round(float(probs[1]) * 100, 2)
    return result_label, confidence, spam_probability


@app.route("/predict", methods=["POST"])
def predict():
    """Analyze the submitted email text and return the prediction result."""
    email_text = request.form.get("email_content", "").strip()
    model_ready = model is not None and vectorizer is not None

    if not email_text:
        return render_template(
            "index.html",
            error="Please enter or paste an email message before clicking Check Email.",
            model_ready=model_ready,
        )

    if not model_ready:
        return render_template(
            "index.html",
            error="The machine learning model is not loaded yet. Please run 'python train_model.py' first and restart the server.",
            email_text=email_text,
            model_ready=False,
        )

    try:
        result_label, confidence, spam_probability = analyze_email(email_text)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = get_db_connection()
        conn.execute(
            """
            INSERT INTO predictions (email_content, prediction, confidence, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (email_text, result_label, confidence, timestamp),
        )
        conn.commit()
        conn.close()

        return render_template(
            "index.html",
            email_text=email_text,
            result=result_label,
            confidence=confidence,
            spam_probability=spam_probability,
            model_ready=True,
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"An error occurred while analyzing the email: {str(e)}",
            email_text=email_text,
            model_ready=True,
        )


@app.route("/history")
def history():
    """Display prediction history with optional search and filter."""
    search_query = request.args.get("search", "").strip()
    filter_type = request.args.get("filter", "ALL").upper()

    query = "SELECT * FROM predictions WHERE 1=1"
    params = []

    if search_query:
        query += " AND email_content LIKE ?"
        params.append(f"%{search_query}%")

    if filter_type in ("SPAM", "NOT SPAM"):
        query += " AND prediction = ?"
        params.append(filter_type)

    query += " ORDER BY id DESC"

    conn = get_db_connection()
    records = conn.execute(query, params).fetchall()
    conn.close()

    return render_template(
        "history.html",
        records=records,
        search_query=search_query,
        filter_type=filter_type,
    )


@app.route("/delete/<int:record_id>", methods=["POST"])
def delete_record(record_id):
    """Delete a single prediction record by ID."""
    try:
        conn = get_db_connection()
        conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
        conn.commit()
        conn.close()
        flash("Prediction record deleted successfully.", "success")
    except Exception as e:
        flash(f"Error deleting record: {str(e)}", "error")

    return redirect(url_for("history"))


@app.route("/clear-history", methods=["POST"])
def clear_history():
    """Delete all records from the prediction history."""
    try:
        conn = get_db_connection()
        conn.execute("DELETE FROM predictions")
        conn.commit()
        conn.close()
        flash("All prediction history has been cleared.", "success")
    except Exception as e:
        flash(f"Error clearing history: {str(e)}", "error")

    return redirect(url_for("history"))


@app.route("/about")
def about():
    """Render the About page."""
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)