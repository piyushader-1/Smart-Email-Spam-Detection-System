import re
from collections import Counter
import numpy as np

# Standard English stop words subset matching scikit-learn's ENGLISH_STOP_WORDS
ENGLISH_STOP_WORDS = frozenset({
    "a", "about", "above", "across", "after", "afterwards", "again", "against",
    "all", "almost", "alone", "along", "already", "also", "although", "always",
    "am", "among", "amongst", "amoungst", "amount", "an", "and", "another",
    "any", "anyhow", "anyone", "anything", "anyway", "anywhere", "are",
    "around", "as", "at", "back", "be", "became", "because", "become",
    "becomes", "becoming", "been", "before", "beforehand", "behind", "being",
    "below", "beside", "besides", "between", "beyond", "bill", "both",
    "bottom", "but", "by", "call", "can", "cannot", "cant", "co", "con",
    "could", "couldnt", "cry", "de", "describe", "detail", "do", "done",
    "down", "due", "during", "each", "eg", "eight", "either", "eleven", "else",
    "elsewhere", "empty", "enough", "etc", "even", "ever", "every", "everyone",
    "everything", "everywhere", "except", "few", "fifteen", "fifty", "fill",
    "find", "fire", "first", "five", "for", "former", "formerly", "forty",
    "found", "four", "from", "front", "full", "further", "get", "give", "go",
    "had", "has", "hasnt", "have", "he", "hence", "her", "here", "hereafter",
    "hereby", "herein", "hereupon", "hers", "herself", "him", "himself", "his",
    "how", "however", "hundred", "i", "ie", "if", "in", "inc", "indeed",
    "interest", "into", "is", "it", "its", "itself", "keep", "last", "latter",
    "latterly", "least", "less", "ltd", "made", "many", "may", "me",
    "meanwhile", "might", "mill", "mine", "more", "moreover", "most", "mostly",
    "move", "much", "must", "my", "myself", "name", "namely", "neither",
    "never", "nevertheless", "next", "nine", "no", "nobody", "none", "noone",
    "nor", "not", "nothing", "now", "nowhere", "of", "off", "often", "on",
    "once", "one", "only", "onto", "or", "other", "others", "otherwise", "our",
    "ours", "ourselves", "out", "over", "own", "part", "per", "perhaps",
    "please", "put", "rather", "re", "same", "see", "seem", "seemed",
    "seeming", "seems", "serious", "several", "she", "should", "show", "side",
    "since", "sincere", "six", "sixty", "so", "some", "somehow", "someone",
    "something", "sometime", "sometimes", "somewhere", "still", "such",
    "system", "take", "ten", "than", "that", "the", "their", "them",
    "themselves", "then", "thence", "there", "thereafter", "thereby",
    "therefore", "therein", "thereupon", "these", "they", "thick", "thin",
    "third", "this", "those", "though", "three", "through", "throughout",
    "thru", "thus", "to", "together", "too", "top", "toward", "towards",
    "twelve", "twenty", "two", "un", "under", "until", "up", "upon", "us",
    "very", "via", "was", "we", "well", "were", "what", "whatever", "when",
    "whence", "whenever", "where", "whereafter", "whereas", "whereby",
    "wherein", "whereupon", "wherever", "whether", "which", "while", "whither",
    "who", "whoever", "whole", "whom", "whose", "why", "will", "with",
    "within", "without", "would", "yet", "you", "your", "yours", "yourself",
    "yourselves",
})

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def clean_text(text):
    """Preprocess email text by lowercasing and removing URLs, punctuation, and extra spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class PureTfidfVectorizer:
    """NumPy-based TF-IDF vectorizer fallback compatible with scikit-learn's interface."""

    def __init__(self, stop_words="english", max_features=5000):
        self.stop_words = ENGLISH_STOP_WORDS if stop_words == "english" else frozenset()
        self.max_features = max_features
        self.vocabulary_ = {}
        self.idf_ = None

    def _tokenize(self, text):
        return [tok for tok in _TOKEN_RE.findall(text) if tok not in self.stop_words]

    def fit_transform(self, documents):
        doc_tokens = [self._tokenize(doc) for doc in documents]
        n_docs = len(doc_tokens)

        term_freq = Counter()
        doc_freq = Counter()
        for tokens in doc_tokens:
            term_freq.update(tokens)
            doc_freq.update(set(tokens))

        # Keep top max_features by total term frequency, sorted alphabetically on ties
        most_common = sorted(
            term_freq.items(),
            key=lambda item: (-item[1], item[0]),
        )
        if self.max_features is not None:
            most_common = most_common[: self.max_features]

        vocab_terms = sorted(term for term, _ in most_common)
        self.vocabulary_ = {term: idx for idx, term in enumerate(vocab_terms)}

        df_arr = np.array([doc_freq[term] for term in vocab_terms], dtype=np.float64)
        # Smooth IDF matching scikit-learn default: log((1 + n) / (1 + df)) + 1
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + df_arr)) + 1.0

        return self._build_matrix(doc_tokens)

    def transform(self, documents):
        doc_tokens = [self._tokenize(doc) for doc in documents]
        return self._build_matrix(doc_tokens)

    def _build_matrix(self, doc_tokens):
        n_docs = len(doc_tokens)
        n_features = len(self.vocabulary_)
        matrix = np.zeros((n_docs, n_features), dtype=np.float64)

        for row_idx, tokens in enumerate(doc_tokens):
            counts = Counter(tokens)
            for term, count in counts.items():
                col_idx = self.vocabulary_.get(term)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = count

        if n_features > 0:
            matrix *= self.idf_
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix /= norms

        return matrix


class PureMultinomialNB:
    """NumPy-based Multinomial Naive Bayes classifier fallback."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        n_features = X_arr.shape[1]

        class_counts = np.zeros(n_classes, dtype=np.float64)
        feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)

        for idx, cls in enumerate(self.classes_):
            mask = y_arr == cls
            class_counts[idx] = np.sum(mask)
            feature_counts[idx] = np.sum(X_arr[mask], axis=0)

        self.class_log_prior_ = np.log(class_counts / np.sum(class_counts))
        smoothed_fc = feature_counts + self.alpha
        smoothed_cc = np.sum(smoothed_fc, axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_fc / smoothed_cc)
        return self

    def _joint_log_likelihood(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        max_jll = np.max(jll, axis=1, keepdims=True)
        log_prob = jll - (max_jll + np.log(np.sum(np.exp(jll - max_jll), axis=1, keepdims=True)))
        return np.exp(log_prob)

    def predict(self, X):
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]


def pure_train_test_split(X, y, test_size=0.2, random_state=42, stratify=None):
    """Stratified train/test split using NumPy."""
    rng = np.random.default_rng(random_state)
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)

    train_indices = []
    test_indices = []

    if stratify is not None:
        strat_arr = np.asarray(stratify)
        for cls in np.unique(strat_arr):
            cls_idx = np.where(strat_arr == cls)[0]
            rng.shuffle(cls_idx)
            n_test = max(1, int(round(len(cls_idx) * test_size)))
            test_indices.extend(cls_idx[:n_test])
            train_indices.extend(cls_idx[n_test:])
    else:
        indices = np.arange(len(X_arr))
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_size)))
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return X_arr[train_indices], X_arr[test_indices], y_arr[train_indices], y_arr[test_indices]


def pure_evaluate_predictions(y_true, y_pred):
    """Compute accuracy, precision, recall, F1, and a formatted classification report."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))

    total = len(y_t)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    ham_prec = tn / (tn + fn) if (tn + fn) else 0.0
    ham_rec = tn / (tn + fp) if (tn + fp) else 0.0
    ham_f1 = (2 * ham_prec * ham_rec / (ham_prec + ham_rec)) if (ham_prec + ham_rec) else 0.0

    report = (
        f"                precision    recall  f1-score   support\n\n"
        f"Not Spam (Ham)     {ham_prec:0.2f}      {ham_rec:0.2f}      {ham_f1:0.2f}       {tn + fp}\n"
        f"          Spam     {precision:0.2f}      {recall:0.2f}      {f1:0.2f}       {tp + fn}\n"
    )
    return accuracy, precision, recall, f1, report
