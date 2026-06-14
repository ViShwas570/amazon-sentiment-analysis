"""
Text preprocessing utilities for Amazon review sentiment analysis.
Shared between train.py and app.py to ensure consistent text processing.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (silently)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Initialize once
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words('english'))

# Keep some negation words — they're crucial for sentiment
_keep_words = {'not', 'no', 'nor', 'neither', 'never', 'none',
               'nothing', 'nowhere', 'hardly', 'barely', 'scarcely',
               "don't", "doesn't", "didn't", "won't", "wouldn't",
               "couldn't", "shouldn't", "isn't", "aren't", "wasn't",
               "weren't", "hasn't", "haven't", "hadn't", "can't",
               'but', 'however', 'although', 'though', 'yet'}
_stop_words -= _keep_words


def clean_html(text: str) -> str:
    """Remove HTML tags and entities."""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    return text


def clean_text(text: str) -> str:
    """
    Full text cleaning pipeline:
    1. Remove HTML tags
    2. Lowercase
    3. Remove URLs
    4. Remove email addresses
    5. Remove numbers (but keep words with numbers like '5-star')
    6. Remove excessive punctuation but keep sentence structure
    7. Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""

    # Remove HTML
    text = clean_html(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)

    # Remove special characters but keep apostrophes for contractions
    text = re.sub(r"[^a-zA-Z\s']", ' ', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def preprocess_review(text: str) -> str:
    """
    Complete preprocessing pipeline for a single review.
    Used by both training and inference for consistency.

    Steps:
        1. Clean text (HTML, URLs, special chars)
        2. Tokenize
        3. Remove stopwords (keeping negations)
        4. Lemmatize
        5. Rejoin

    Args:
        text: Raw review text

    Returns:
        Preprocessed text string
    """
    # Step 1: Clean
    text = clean_text(text)

    # Step 2: Tokenize (simple split — fast and effective)
    tokens = text.split()

    # Step 3 & 4: Remove stopwords + lemmatize
    tokens = [
        _lemmatizer.lemmatize(word)
        for word in tokens
        if word not in _stop_words and len(word) > 1
    ]

    # Step 5: Rejoin
    return ' '.join(tokens)


def preprocess_batch(texts: list) -> list:
    """Preprocess a batch of reviews."""
    return [preprocess_review(text) for text in texts]
