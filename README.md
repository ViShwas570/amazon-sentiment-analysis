# 🔮 Amazon Customer Reviews — Sentiment Analyzer

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)
![Accuracy](https://img.shields.io/badge/Accuracy-88%25+-brightgreen)

An AI-powered sentiment analysis tool that classifies Amazon customer reviews as **Positive** or **Negative** with **≥ 88% accuracy** using TF-IDF vectorization and Logistic Regression.

---

## ✨ Features

- 🔍 **Single Review Analysis** — Type or paste any review and get instant sentiment prediction with confidence scores
- 📊 **Batch Analysis** — Upload CSV files or paste multiple reviews for bulk processing
- 📈 **Model Dashboard** — View accuracy, precision, recall, F1-score, and confusion matrix
- 🎨 **Premium Dark UI** — Glassmorphism design with smooth animations and Plotly visualizations
- 💾 **Export Results** — Download batch analysis results as CSV

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/ViShwas570/amazon-sentiment-analysis.git
cd amazon-sentiment-analysis

# Install dependencies
pip install -r requirements.txt

# Train the model (downloads Amazon Polarity dataset)
python train.py

# Launch the app
streamlit run app.py
```

---

## 🧠 Model Architecture

| Component | Details |
|---|---|
| **Feature Extraction** | TF-IDF Vectorizer (50K features, unigrams + bigrams) |
| **Model** | Logistic Regression (C=1.0, LBFGS solver) |
| **Dataset** | Amazon Polarity (200K balanced sample) |
| **Preprocessing** | HTML removal, stopword filtering (preserving negations), lemmatization |
| **Accuracy** | ≥ 88% on test set |

### Why TF-IDF + Logistic Regression?

- 🎯 **Proven**: Consistently achieves 88–92% on Amazon binary sentiment tasks
- ⚡ **Lightweight**: ~50MB model file, sub-millisecond inference
- 🔍 **Interpretable**: Clear feature importances for positive/negative words
- 📦 **No GPU Required**: Runs on any machine, deploys easily

---

## 📁 Project Structure

```
amazon-sentiment-analysis/
├── app.py                      # Streamlit web application
├── train.py                    # Model training pipeline
├── requirements.txt            # Python dependencies
├── .gitignore
├── README.md
├── model/
│   ├── sentiment_model.pkl     # Trained model
│   ├── tfidf_vectorizer.pkl    # Fitted vectorizer
│   └── metrics.json            # Training metrics
├── utils/
│   ├── __init__.py
│   └── preprocessing.py        # Text preprocessing utilities
└── .streamlit/
    └── config.toml             # Streamlit theme configuration
```

---

## 📊 Performance Metrics

| Metric | Score |
|---|---|
| **Accuracy** | ≥ 88% |
| **Precision** | ≥ 88% |
| **Recall** | ≥ 88% |
| **F1 Score** | ≥ 88% |

---

## 🛠️ Tech Stack

- **Python 3.12** — Core language
- **scikit-learn** — ML model training
- **NLTK** — Text preprocessing
- **Streamlit** — Web application
- **Plotly** — Interactive visualizations
- **HuggingFace Datasets** — Data loading

---

## 📝 License

This project is licensed under the MIT License.

---

## 👤 Author

**ViShwas570** — [GitHub](https://github.com/ViShwas570)

---

<p align="center">
  Built with ❤️ using Python & Streamlit
</p>
