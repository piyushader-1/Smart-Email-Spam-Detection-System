# Smart Email Spam Detection System — Project Explanation

A simple, privacy-first, **100% offline** Machine Learning web application that detects whether an email is **SPAM** or **NOT SPAM (HAM)** and stores prediction history locally in SQLite.

---

## 1. How the Project Works (Step-by-Step)

```
User pastes email ──▶ Text Cleaning (clean_text) ──▶ TF-IDF Vectorizer ──▶ Multinomial Naive Bayes
                                                                                   │
SQLite History DB ◀── Calibrated Percentage (0–100%) ◀── Raw Probabilities ────────┘
```

1. **Input**: The user pastes an email message on the Home dashboard (`/`).
2. **Preprocessing (`clean_text`)**: Lowercases text, removes URLs (`http...`, `www...`), strips numbers/punctuation, and collapses extra spaces.
3. **TF-IDF Vectorization**: Converts cleaned words into numerical importance weights (ignoring common English stop words like *the*, *is*, *and*).
4. **Classification (Multinomial Naive Bayes)**: Predicts class `1` (`SPAM`) or `0` (`NOT SPAM`) and computes class probabilities.
5. **Probability Calibration (`calibrate_probabilities`)**: Softens extreme Naive Bayes log-odds with temperature scaling (`T = 1.8`) so confidence percentages reflect the strength of the email content instead of saturating at a flat `100%`.
6. **Local Storage**: Every prediction is saved to `database/spam_history.db` (SQLite) so you can search, filter, or delete records on `/history`.

---

## 2. Project File Structure

| File / Folder | Purpose |
| :--- | :--- |
| `app.py` | Flask web server with routes `/`, `/predict`, `/history`, `/delete/<id>`, `/clear-history`, `/about`. |
| `train_model.py` | Loads `dataset/spam.csv`, trains TF-IDF + Multinomial Naive Bayes, evaluates accuracy, and saves `.pkl` files into `model/`. |
| `ml_utils.py` | Shared `clean_text()` helper plus a pure-NumPy TF-IDF & Naive Bayes fallback (used automatically if `scikit-learn` DLLs are blocked by OS policy). |
| `test_app.py` | Automated `unittest` suite testing all routes, static assets, predictions, and SQLite CRUD operations. |
| `dataset/spam.csv` | Labeled dataset of 2,000 emails (`1000` spam, `1000` ham) with `label,text` columns. |
| `model/` | Stores trained `spam_model.pkl` and `tfidf_vectorizer.pkl`. |
| `database/spam_history.db` | Local SQLite database storing the `predictions` table. |
| `templates/` | Jinja2 HTML templates (`index.html`, `history.html`, `about.html`). |
| `static/` | Frontend CSS (`static/css/style.css`) and JavaScript (`static/js/script.js` for dark mode, clear button, and loading state). |

---

## 3. Database Schema (`predictions` Table)

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Unique record ID |
| `email_content` | `TEXT NOT NULL` | Original email text submitted |
| `prediction` | `TEXT NOT NULL` | `"SPAM"` or `"NOT SPAM"` |
| `confidence` | `REAL NOT NULL` | Calibrated confidence percentage |
| `timestamp` | `TEXT NOT NULL` | Date & time (`YYYY-MM-DD HH:MM:SS`) |

---

## 4. How to Run the Project

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the model**:
   ```bash
   python train_model.py
   ```
3. **Run automated tests**:
   ```bash
   python -m unittest test_app.py -v
   ```
4. **Start the web server**:
   ```bash
   python app.py
   ```
   Then open `http://127.0.0.1:5000` in your browser.
