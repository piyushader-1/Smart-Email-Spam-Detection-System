import os
import pandas as pd
import joblib

from ml_utils import (
    clean_text,
    PureTfidfVectorizer,
    PureMultinomialNB,
    pure_train_test_split,
    pure_evaluate_predictions,
)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
    SKLEARN_AVAILABLE = True
except (ImportError, OSError):
    SKLEARN_AVAILABLE = False

# Define file paths relative to this script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "spam.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")


def load_dataset(path):
    """Load the local CSV dataset and normalize column names."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Please place your spam.csv file inside the 'dataset/' folder."
        )

    # Try UTF-8 first, fall back to latin-1 (common for Kaggle spam.csv)
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    # Support ('v1', 'v2'), ('label', 'message'), ('label', 'text'), and ('Category', 'Message')
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    elif "label" in df.columns and "message" in df.columns:
        df = df[["label", "message"]]
    elif "label" in df.columns and "text" in df.columns:
        df = df[["label", "text"]].rename(columns={"text": "message"})
    elif "Category" in df.columns and "Message" in df.columns:
        df = df[["Category", "Message"]].rename(columns={"Category": "label", "Message": "message"})
    else:
        raise ValueError(
            f"Could not find expected columns. Found: {list(df.columns)}. "
            "Expected ('label', 'message'), ('label', 'text'), or ('v1', 'v2')."
        )

    # Drop missing rows
    df = df.dropna(subset=["label", "message"]).copy()

    # Standardize labels to lowercase strings: 'spam' or 'ham'
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])]

    return df


def main():
    print("Loading dataset...")
    df = load_dataset(DATASET_PATH)
    print(f"Total valid records loaded: {len(df)}")
    print(df["label"].value_counts())

    # 1. Clean the email text
    print("\nCleaning text...")
    df["clean_message"] = df["message"].apply(clean_text)

    # 2. Map labels to binary values (ham = 0, spam = 1)
    X = df["clean_message"]
    y = df["label"].map({"ham": 0, "spam": 1})

    # 3. Split into training (80%) and testing (20%) sets
    if SKLEARN_AVAILABLE:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 4. Convert text into numerical features using TF-IDF
        print("Vectorizing text with TF-IDF (scikit-learn)...")
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        # 5. Train the Multinomial Naive Bayes model
        print("Training Multinomial Naive Bayes classifier...")
        model = MultinomialNB()
        model.fit(X_train_tfidf, y_train)

        # 6. Evaluate the model
        y_pred = model.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        report = classification_report(y_test, y_pred, target_names=["Not Spam (Ham)", "Spam"], zero_division=0)
    else:
        print("scikit-learn unavailable in this environment; using NumPy fallback...")
        X_train, X_test, y_train, y_test = pure_train_test_split(
            X.to_numpy(), y.to_numpy(), test_size=0.2, random_state=42, stratify=y.to_numpy()
        )

        print("Vectorizing text with TF-IDF (NumPy fallback)...")
        vectorizer = PureTfidfVectorizer(stop_words="english", max_features=5000)
        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        print("Training Multinomial Naive Bayes classifier...")
        model = PureMultinomialNB()
        model.fit(X_train_tfidf, y_train)

        y_pred = model.predict(X_test_tfidf)
        accuracy, precision, recall, f1, report = pure_evaluate_predictions(y_test, y_pred)

    print("\n=== Model Evaluation Results ===")
    print(f"Accuracy  : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision : {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall    : {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1-Score  : {f1:.4f} ({f1 * 100:.2f}%)")
    print("\nClassification Report:")
    print(report)

    # 7. Save the trained model and vectorizer locally
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")
    print("\nTraining complete! You can now run 'python app.py'.")


if __name__ == "__main__":
    main()