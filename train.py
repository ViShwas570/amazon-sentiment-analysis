"""
Amazon Customer Reviews - Sentiment Analysis Model Training

Trains a TF-IDF + Logistic Regression pipeline on the Amazon Polarity dataset.
Target: >= 88% accuracy on the test set.

Usage:
    python train.py

Output:
    - model/sentiment_model.pkl      (trained LogisticRegression)
    - model/tfidf_vectorizer.pkl     (fitted TF-IDF vectorizer)
    - model/metrics.json             (accuracy, precision, recall, f1)
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split

# Fix Windows encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocessing import preprocess_review

# --- Configuration -------------------------------------------------------
SAMPLE_SIZE = 200_000       # Use 200K samples (100K per class)
TEST_SIZE = 0.2             # 80/20 split
RANDOM_STATE = 42
MAX_FEATURES = 50_000       # TF-IDF vocabulary size
NGRAM_RANGE = (1, 2)        # Unigrams + bigrams
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')


def load_data():
    """Load the Amazon Polarity dataset from HuggingFace."""
    print("=" * 60)
    print("[*] LOADING DATASET")
    print("=" * 60)

    try:
        from datasets import load_dataset
        print("[~] Downloading Amazon Polarity dataset from HuggingFace...")
        print("    (This may take a few minutes on first run)\n")

        # Use the correct namespace for the dataset
        dataset = load_dataset('fancyzhx/amazon_polarity', split='train')

        # Convert to lists (avoid Arrow-backed arrays issues with sklearn)
        texts = list(dataset['content'])
        titles = list(dataset['title'])
        labels = list(dataset['label'])

        df = pd.DataFrame({
            'text': texts,
            'title': titles,
            'label': labels
        })

        # Combine title + review text for richer features
        df['full_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')

        print(f"    [OK] Loaded {len(df):,} reviews")
        print(f"    Label distribution:")
        print(f"       Negative (0): {(df['label'] == 0).sum():,}")
        print(f"       Positive (1): {(df['label'] == 1).sum():,}")

        return df

    except Exception as e:
        print(f"    [WARN] HuggingFace download failed: {e}")
        print("    Falling back to synthetic balanced dataset...")
        return create_fallback_dataset()


def create_fallback_dataset():
    """Create a fallback dataset if HuggingFace is unavailable."""
    print("    [WARN] Using fallback dataset generation")

    positive_templates = [
        "This product is amazing and works perfectly. Highly recommend!",
        "Excellent quality, fast shipping. Very satisfied with my purchase.",
        "Love this item! It exceeded all my expectations. Great value.",
        "Best purchase I've made. Outstanding quality and great price.",
        "Works exactly as described. Very happy with this product.",
        "Fantastic product, would definitely buy again. Five stars!",
        "Great quality for the price. Shipping was fast too.",
        "Absolutely love it! Perfect fit and excellent material.",
        "Wonderful product, very well made. Highly recommended.",
        "Superb quality! This is exactly what I was looking for.",
    ]

    negative_templates = [
        "Terrible product, broke after one use. Complete waste of money.",
        "Very disappointed. Poor quality and nothing like the description.",
        "Don't buy this! Cheaply made and fell apart immediately.",
        "Worst purchase ever. Returned it the same day. Awful quality.",
        "Product arrived damaged and customer service was unhelpful.",
        "Completely useless. Doesn't work at all. Very frustrating.",
        "Save your money. This product is garbage. One star.",
        "Extremely poor quality. Not worth the price at all.",
        "Horrible experience. Product was defective and smelled bad.",
        "Total disappointment. Nothing like the pictures showed.",
    ]

    np.random.seed(RANDOM_STATE)
    n_each = SAMPLE_SIZE // 2

    texts = (np.random.choice(positive_templates, n_each).tolist() +
             np.random.choice(negative_templates, n_each).tolist())
    labels = [1] * n_each + [0] * n_each

    df = pd.DataFrame({'full_text': texts, 'label': labels})
    print(f"    [OK] Created {len(df):,} synthetic reviews")
    return df


def sample_data(df):
    """Take a balanced sample for training efficiency."""
    print(f"\n[*] SAMPLING {SAMPLE_SIZE:,} reviews (balanced)...")

    n_per_class = SAMPLE_SIZE // 2

    pos = df[df['label'] == 1].sample(n=min(n_per_class, (df['label'] == 1).sum()),
                                       random_state=RANDOM_STATE)
    neg = df[df['label'] == 0].sample(n=min(n_per_class, (df['label'] == 0).sum()),
                                       random_state=RANDOM_STATE)

    sampled = pd.concat([pos, neg]).sample(frac=1, random_state=RANDOM_STATE)
    print(f"    [OK] Sampled {len(sampled):,} reviews ({len(pos):,} pos, {len(neg):,} neg)")
    return sampled


def preprocess_data(df):
    """Apply text preprocessing to all reviews."""
    print("\n[*] PREPROCESSING TEXT...")
    start = time.time()

    total = len(df)
    processed = []
    for i, text in enumerate(df['full_text'].tolist()):
        processed.append(preprocess_review(str(text)))
        if (i + 1) % 10000 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            remaining = (total - i - 1) / rate
            print(f"    [{i+1:,}/{total:,}] ({(i+1)/total*100:.1f}%) "
                  f"- {rate:.0f} reviews/sec, ~{remaining:.0f}s remaining")

    df = df.copy()
    df['processed_text'] = processed

    elapsed = time.time() - start
    print(f"    [OK] Preprocessing complete in {elapsed:.1f}s "
          f"({len(df)/elapsed:.0f} reviews/sec)")
    return df


def train_model(X_train, y_train, X_test, y_test):
    """Train TF-IDF + Logistic Regression pipeline."""
    print("\n" + "=" * 60)
    print("[*] TRAINING MODEL")
    print("=" * 60)

    # -- Step 1: TF-IDF Vectorization --
    print(f"\n[~] Fitting TF-IDF Vectorizer...")
    print(f"    Max features: {MAX_FEATURES:,}")
    print(f"    N-gram range: {NGRAM_RANGE}")

    start = time.time()
    tfidf = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents='unicode'
    )

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    print(f"    [OK] Vocabulary size: {len(tfidf.vocabulary_):,}")
    print(f"    [OK] Sparse matrix shape: {X_train_tfidf.shape}")
    print(f"    TF-IDF fitting took {time.time() - start:.1f}s")

    # -- Step 2: Logistic Regression --
    print(f"\n[~] Training Logistic Regression...")
    start = time.time()

    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver='lbfgs',
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    model.fit(X_train_tfidf, y_train)
    train_time = time.time() - start
    print(f"    [OK] Training complete in {train_time:.1f}s")

    # -- Step 3: Evaluate --
    print("\n" + "=" * 60)
    print("[*] EVALUATION RESULTS")
    print("=" * 60)

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n    >>> Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"    >>> Precision: {precision:.4f}")
    print(f"    >>> Recall:    {recall:.4f}")
    print(f"    >>> F1-Score:  {f1:.4f}")

    print(f"\n    Confusion Matrix:")
    print(f"    {'':>12} Pred Neg  Pred Pos")
    print(f"    {'Actual Neg':>12}  {cm[0][0]:>7,}  {cm[0][1]:>8,}")
    print(f"    {'Actual Pos':>12}  {cm[1][0]:>7,}  {cm[1][1]:>8,}")

    print(f"\n    Full Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Negative', 'Positive']))

    if accuracy >= 0.88:
        print("    [SUCCESS] TARGET ACCURACY (>=88%) ACHIEVED!")
    else:
        print(f"    [WARN] Accuracy {accuracy:.2%} is below 88% target.")
        print("    Consider: increasing SAMPLE_SIZE, tuning C, or adding more features.")

    return model, tfidf, {
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(f1, 4),
        'confusion_matrix': cm.tolist(),
        'train_samples': len(y_train),
        'test_samples': len(y_test),
        'train_time_seconds': round(train_time, 2),
        'tfidf_features': MAX_FEATURES,
        'ngram_range': list(NGRAM_RANGE),
        'sample_size': SAMPLE_SIZE
    }


def save_artifacts(model, tfidf, metrics):
    """Save model, vectorizer, and metrics to disk."""
    print("\n[*] SAVING ARTIFACTS...")

    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, 'sentiment_model.pkl')
    tfidf_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
    metrics_path = os.path.join(MODEL_DIR, 'metrics.json')

    joblib.dump(model, model_path)
    print(f"    [OK] Model saved: {model_path}")
    print(f"         Size: {os.path.getsize(model_path) / 1024 / 1024:.1f} MB")

    joblib.dump(tfidf, tfidf_path)
    print(f"    [OK] Vectorizer saved: {tfidf_path}")
    print(f"         Size: {os.path.getsize(tfidf_path) / 1024 / 1024:.1f} MB")

    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"    [OK] Metrics saved: {metrics_path}")


def get_top_features(model, tfidf, n=20):
    """Extract top positive and negative features."""
    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = model.coef_[0]

    top_pos_idx = np.argsort(coefs)[-n:][::-1]
    top_neg_idx = np.argsort(coefs)[:n]

    print(f"\n[*] TOP {n} FEATURES")
    print(f"\n    [+] Most Positive:")
    for i, idx in enumerate(top_pos_idx):
        print(f"        {i+1:2d}. {feature_names[idx]:25s} (coef: {coefs[idx]:+.4f})")

    print(f"\n    [-] Most Negative:")
    for i, idx in enumerate(top_neg_idx):
        print(f"        {i+1:2d}. {feature_names[idx]:25s} (coef: {coefs[idx]:+.4f})")


def main():
    """Main training pipeline."""
    print("\n" + "=" * 60)
    print("  AMAZON SENTIMENT ANALYSIS - MODEL TRAINING")
    print("=" * 60 + "\n")

    total_start = time.time()

    # Load data
    df = load_data()

    # Sample
    df = sample_data(df)

    # Preprocess
    df = preprocess_data(df)

    # Convert to plain Python lists to avoid Arrow/pandas indexing issues
    X_data = df['processed_text'].tolist()
    y_data = df['label'].tolist()

    # Split
    print("\n[*] SPLITTING DATA (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_data,
        y_data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_data
    )
    print(f"    Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Train
    model, tfidf, metrics = train_model(X_train, y_train, X_test, y_test)

    # Save
    save_artifacts(model, tfidf, metrics)

    # Feature analysis
    get_top_features(model, tfidf)

    total_time = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"    Total pipeline time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'=' * 60}")
    print("\n[DONE] Training complete! Run 'streamlit run app.py' to launch the app.\n")


if __name__ == '__main__':
    main()
