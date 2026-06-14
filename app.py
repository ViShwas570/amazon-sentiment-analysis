"""
Amazon Customer Reviews — Sentiment Analysis Web App

A premium Streamlit application for analyzing sentiment of Amazon product reviews.
Features single review analysis, batch processing, and a model performance dashboard.

Usage:
    streamlit run app.py
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from io import StringIO

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocessing import preprocess_review

# ─── Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Amazon Sentiment Analyzer",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global Overrides ── */
    * { font-family: 'Inter', sans-serif !important; }

    .stApp {
        background: linear-gradient(145deg, #0a0a14 0%, #0f0f1a 30%, #141428 60%, #0f0f1a 100%);
    }

    /* ── Header Hero ── */
    .hero-container {
        text-align: center;
        padding: 2rem 1rem 1.5rem;
        margin-bottom: 1.5rem;
    }

    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #7C3AED, #3B82F6, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }

    .hero-subtitle {
        font-size: 1.1rem;
        color: #94A3B8;
        font-weight: 300;
        letter-spacing: 0.5px;
    }

    /* ── Glass Card ── */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(124, 58, 237, 0.15);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0.75rem 0;
        backdrop-filter: blur(20px);
        transition: all 0.3s ease;
    }

    .glass-card:hover {
        border-color: rgba(124, 58, 237, 0.35);
        box-shadow: 0 8px 32px rgba(124, 58, 237, 0.1);
    }

    /* ── Result Cards ── */
    .result-positive {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(16, 185, 129, 0.02));
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    .result-negative {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.08), rgba(239, 68, 68, 0.02));
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    .result-emoji { font-size: 4rem; margin-bottom: 0.5rem; }

    .result-label {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    .result-label-pos { color: #10B981; }
    .result-label-neg { color: #EF4444; }

    .confidence-text {
        font-size: 1rem;
        color: #94A3B8;
        font-weight: 400;
    }

    /* ── Metric Cards ── */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }

    .metric-card {
        flex: 1;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(124, 58, 237, 0.15);
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #7C3AED, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }

    /* ── Sample Review Buttons ── */
    .sample-btn {
        display: inline-block;
        padding: 0.5rem 1rem;
        margin: 0.25rem;
        background: rgba(124, 58, 237, 0.1);
        border: 1px solid rgba(124, 58, 237, 0.25);
        border-radius: 8px;
        color: #C4B5FD;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.85rem;
    }

    /* ── Sidebar Styling ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
    }

    /* ── Tab Styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
    }

    /* ── Hide default Streamlit elements ── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* ── Smooth animations ── */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .animate-in {
        animation: fadeIn 0.5s ease-out;
    }

    /* ── Divider ── */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #7C3AED, #3B82F6, transparent);
        border: none;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the trained model and vectorizer."""
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')

    model_path = os.path.join(model_dir, 'sentiment_model.pkl')
    tfidf_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    metrics_path = os.path.join(model_dir, 'metrics.json')

    if not os.path.exists(model_path):
        return None, None, None

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)

    return model, tfidf, metrics


def predict_sentiment(text, model, tfidf):
    """Predict sentiment for a single review."""
    processed = preprocess_review(text)
    features = tfidf.transform([processed])

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    return {
        'label': 'Positive' if prediction == 1 else 'Negative',
        'prediction': int(prediction),
        'confidence': float(max(probabilities)),
        'prob_negative': float(probabilities[0]),
        'prob_positive': float(probabilities[1])
    }


def create_gauge_chart(confidence, sentiment):
    """Create an animated confidence gauge chart."""
    color = '#10B981' if sentiment == 'Positive' else '#EF4444'
    bg_color = 'rgba(16, 185, 129, 0.1)' if sentiment == 'Positive' else 'rgba(239, 68, 68, 0.1)'

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        number={
            'suffix': '%',
            'font': {'size': 36, 'color': color, 'family': 'Inter'}
        },
        gauge={
            'axis': {
                'range': [0, 100],
                'tickwidth': 1,
                'tickcolor': '#334155',
                'dtick': 25,
                'tickfont': {'color': '#64748B', 'size': 10}
            },
            'bar': {'color': color, 'thickness': 0.3},
            'bgcolor': 'rgba(0,0,0,0)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 50], 'color': 'rgba(100, 116, 139, 0.05)'},
                {'range': [50, 75], 'color': 'rgba(100, 116, 139, 0.08)'},
                {'range': [75, 100], 'color': 'rgba(100, 116, 139, 0.12)'},
            ],
            'threshold': {
                'line': {'color': color, 'width': 3},
                'thickness': 0.8,
                'value': confidence * 100
            }
        },
        title={
            'text': 'Confidence Score',
            'font': {'size': 14, 'color': '#94A3B8', 'family': 'Inter'}
        }
    ))

    fig.update_layout(
        height=250,
        margin=dict(l=30, r=30, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Inter'}
    )

    return fig


def create_probability_bar(prob_neg, prob_pos):
    """Create a horizontal probability comparison bar."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=['Sentiment'],
        x=[prob_neg * 100],
        orientation='h',
        name='Negative',
        marker_color='#EF4444',
        text=[f'{prob_neg*100:.1f}%'],
        textposition='inside',
        textfont={'color': 'white', 'size': 13, 'family': 'Inter'}
    ))

    fig.add_trace(go.Bar(
        y=['Sentiment'],
        x=[prob_pos * 100],
        orientation='h',
        name='Positive',
        marker_color='#10B981',
        text=[f'{prob_pos*100:.1f}%'],
        textposition='inside',
        textfont={'color': 'white', 'size': 13, 'family': 'Inter'}
    ))

    fig.update_layout(
        barmode='stack',
        height=80,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.1,
            xanchor='center',
            x=0.5,
            font={'color': '#94A3B8', 'size': 11, 'family': 'Inter'}
        ),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )

    return fig


def create_confusion_matrix_chart(cm):
    """Create a styled confusion matrix heatmap."""
    labels = ['Negative', 'Positive']

    text = [[f'{val:,}' for val in row] for row in cm]

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        text=text,
        texttemplate='%{text}',
        textfont={'size': 16, 'family': 'Inter'},
        colorscale=[[0, '#1a1a2e'], [0.5, '#4C1D95'], [1, '#7C3AED']],
        showscale=False,
        hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>'
    ))

    fig.update_layout(
        title={
            'text': 'Confusion Matrix',
            'font': {'size': 16, 'color': '#E2E8F0', 'family': 'Inter'},
            'x': 0.5
        },
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=350,
        margin=dict(l=80, r=30, t=60, b=60),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis={'side': 'bottom', 'tickfont': {'color': '#94A3B8'}},
        yaxis={'tickfont': {'color': '#94A3B8'}, 'autorange': 'reversed'},
        font={'color': '#94A3B8', 'family': 'Inter'}
    )

    return fig


# ─── Sample Reviews ──────────────────────────────────────────────────
SAMPLE_REVIEWS = {
    "⭐⭐⭐⭐⭐ Great Product": "This product is absolutely amazing! The quality exceeded my expectations. Fast shipping and great packaging. I would highly recommend this to anyone looking for a reliable product. Worth every penny!",
    "⭐ Terrible Quality": "Worst purchase I've ever made. The product arrived broken and the quality is extremely poor. Tried to contact customer service but no response. Complete waste of money. Do not buy this!",
    "⭐⭐⭐⭐ Good Value": "Pretty good product for the price. It does what it says and the build quality is decent. Shipping took a bit longer than expected, but overall I'm satisfied with my purchase.",
    "⭐⭐ Disappointed": "Very disappointed with this product. It looks nothing like the pictures and the material feels cheap. It stopped working after just two weeks. Would not recommend.",
    "⭐⭐⭐⭐⭐ Perfect Gift": "Bought this as a gift for my daughter and she absolutely loves it! The colors are vibrant, the quality is outstanding, and it arrived beautifully wrapped. Will definitely buy again!",
    "⭐ Don't Buy": "Save your money! This is a cheap knockoff that doesn't work. The description is misleading and the product is nothing like what was advertised. Returning immediately."
}


# ─── Main App ─────────────────────────────────────────────────────────
def main():
    # Load model
    model, tfidf, metrics = load_model()

    # ── Hero Section ──
    st.markdown("""
    <div class="hero-container animate-in">
        <div class="hero-title">🔮 Amazon Sentiment Analyzer</div>
        <div class="hero-subtitle">AI-powered review sentiment analysis • TF-IDF + Logistic Regression</div>
    </div>
    <div class="gradient-divider"></div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("⚠️ **Model not found!** Please run `python train.py` first to train the model.")
        st.code("python train.py", language="bash")
        return

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### 🎛️ Model Info")
        if metrics:
            st.markdown(f"""
            <div class="glass-card">
                <div class="metric-value" style="font-size: 2.5rem;">{metrics.get('accuracy', 0)*100:.1f}%</div>
                <div class="metric-label">Model Accuracy</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Precision", f"{metrics.get('precision', 0)*100:.1f}%")
                st.metric("Training Samples", f"{metrics.get('train_samples', 0):,}")
            with col2:
                st.metric("F1 Score", f"{metrics.get('f1_score', 0)*100:.1f}%")
                st.metric("Test Samples", f"{metrics.get('test_samples', 0):,}")

            st.markdown("---")
            st.markdown("### 🔧 Technical Stack")
            st.markdown("""
            - **Model**: Logistic Regression
            - **Features**: TF-IDF Vectorizer
            - **N-grams**: Unigrams + Bigrams
            - **Dataset**: Amazon Polarity
            """)

        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #64748B; font-size: 0.75rem;">
            Built with ❤️ using Streamlit<br>
            © 2026 Amazon Sentiment Analyzer
        </div>
        """, unsafe_allow_html=True)

    # ── Main Content Tabs ──
    tab1, tab2, tab3 = st.tabs(["🔍 **Analyze Review**", "📊 **Batch Analysis**", "📈 **Model Dashboard**"])

    # ══════════════════════════════════════════════════════════════
    # TAB 1: Single Review Analysis
    # ══════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("#### 📝 Enter a Review")

        # Sample reviews
        st.markdown("**Try a sample:**")
        cols = st.columns(3)
        for idx, (label, text) in enumerate(SAMPLE_REVIEWS.items()):
            with cols[idx % 3]:
                if st.button(label, key=f"sample_{idx}", use_container_width=True):
                    st.session_state['review_text'] = text

        review_text = st.text_area(
            "Type or paste an Amazon review below:",
            value=st.session_state.get('review_text', ''),
            height=150,
            placeholder="e.g., 'This product is amazing! Best purchase I've ever made...'",
            key="review_input"
        )

        # Character count
        if review_text:
            st.caption(f"📏 {len(review_text)} characters • {len(review_text.split())} words")

        col_btn, col_clear = st.columns([1, 4])
        with col_btn:
            analyze_btn = st.button("🚀 **Analyze Sentiment**", type="primary",
                                     use_container_width=True)
        with col_clear:
            if st.button("🗑️ Clear"):
                st.session_state['review_text'] = ''
                st.rerun()

        if analyze_btn and review_text.strip():
            with st.spinner("🔮 Analyzing sentiment..."):
                result = predict_sentiment(review_text, model, tfidf)

            st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

            # Results
            col1, col2 = st.columns([1, 1])

            with col1:
                if result['label'] == 'Positive':
                    st.markdown(f"""
                    <div class="result-positive animate-in">
                        <div class="result-emoji">😊</div>
                        <div class="result-label result-label-pos">POSITIVE</div>
                        <div class="confidence-text">Confidence: {result['confidence']*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-negative animate-in">
                        <div class="result-emoji">😞</div>
                        <div class="result-label result-label-neg">NEGATIVE</div>
                        <div class="confidence-text">Confidence: {result['confidence']*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

            with col2:
                st.plotly_chart(
                    create_gauge_chart(result['confidence'], result['label']),
                    use_container_width=True
                )

            # Probability bar
            st.markdown("##### Probability Distribution")
            st.plotly_chart(
                create_probability_bar(result['prob_negative'], result['prob_positive']),
                use_container_width=True
            )

        elif analyze_btn:
            st.warning("⚠️ Please enter a review to analyze.")

    # ══════════════════════════════════════════════════════════════
    # TAB 2: Batch Analysis
    # ══════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("#### 📊 Batch Sentiment Analysis")
        st.markdown("Analyze multiple reviews at once. Upload a CSV or paste reviews.")

        input_method = st.radio(
            "Input method:",
            ["📋 Paste reviews (one per line)", "📁 Upload CSV file"],
            horizontal=True
        )

        reviews_to_analyze = []

        if input_method == "📋 Paste reviews (one per line)":
            batch_text = st.text_area(
                "Paste your reviews (one per line):",
                height=200,
                placeholder="Review 1...\nReview 2...\nReview 3..."
            )
            if batch_text.strip():
                reviews_to_analyze = [r.strip() for r in batch_text.split('\n') if r.strip()]

        else:
            uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
            if uploaded_file:
                df_upload = pd.read_csv(uploaded_file)
                st.markdown(f"**Columns found:** {', '.join(df_upload.columns)}")

                text_col = st.selectbox(
                    "Select the column containing reviews:",
                    df_upload.columns
                )
                reviews_to_analyze = df_upload[text_col].dropna().tolist()

        if reviews_to_analyze:
            st.info(f"📋 {len(reviews_to_analyze)} reviews ready for analysis")

            if st.button("🚀 **Analyze All**", type="primary"):
                progress_bar = st.progress(0)
                results = []

                for i, review in enumerate(reviews_to_analyze):
                    result = predict_sentiment(review, model, tfidf)
                    results.append({
                        'Review': review[:100] + ('...' if len(review) > 100 else ''),
                        'Full Review': review,
                        'Sentiment': result['label'],
                        'Confidence': f"{result['confidence']*100:.1f}%",
                        'Positive %': f"{result['prob_positive']*100:.1f}%",
                        'Negative %': f"{result['prob_negative']*100:.1f}%"
                    })
                    progress_bar.progress((i + 1) / len(reviews_to_analyze))

                df_results = pd.DataFrame(results)

                # Summary metrics
                st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

                n_pos = sum(1 for r in results if r['Sentiment'] == 'Positive')
                n_neg = len(results) - n_pos

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Reviews", len(results))
                with col2:
                    st.metric("Positive 😊", n_pos)
                with col3:
                    st.metric("Negative 😞", n_neg)
                with col4:
                    st.metric("Positive Rate", f"{n_pos/len(results)*100:.1f}%")

                # Pie chart
                fig_pie = go.Figure(data=[go.Pie(
                    labels=['Positive', 'Negative'],
                    values=[n_pos, n_neg],
                    marker=dict(colors=['#10B981', '#EF4444']),
                    hole=0.5,
                    textinfo='label+percent',
                    textfont=dict(size=14, color='white', family='Inter')
                )])
                fig_pie.update_layout(
                    height=350,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': '#E2E8F0', 'family': 'Inter'},
                    showlegend=False,
                    title={
                        'text': 'Sentiment Distribution',
                        'font': {'size': 16, 'color': '#E2E8F0'},
                        'x': 0.5
                    }
                )
                st.plotly_chart(fig_pie, use_container_width=True)

                # Results table
                st.markdown("##### 📋 Detailed Results")
                display_df = df_results.drop('Full Review', axis=1)
                st.dataframe(display_df, use_container_width=True, height=400)

                # Download button
                csv = df_results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results (CSV)",
                    data=csv,
                    file_name="sentiment_analysis_results.csv",
                    mime="text/csv"
                )

    # ══════════════════════════════════════════════════════════════
    # TAB 3: Model Dashboard
    # ══════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("#### 📈 Model Performance Dashboard")

        if not metrics:
            st.warning("No metrics available. Train the model first.")
            return

        # Metrics row
        st.markdown(f"""
        <div class="metric-row animate-in">
            <div class="metric-card">
                <div class="metric-value">{metrics.get('accuracy', 0)*100:.1f}%</div>
                <div class="metric-label">Accuracy</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metrics.get('precision', 0)*100:.1f}%</div>
                <div class="metric-label">Precision</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metrics.get('recall', 0)*100:.1f}%</div>
                <div class="metric-label">Recall</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{metrics.get('f1_score', 0)*100:.1f}%</div>
                <div class="metric-label">F1 Score</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            # Confusion Matrix
            if 'confusion_matrix' in metrics:
                cm = np.array(metrics['confusion_matrix'])
                st.plotly_chart(
                    create_confusion_matrix_chart(cm),
                    use_container_width=True
                )

        with col2:
            # Metrics bar chart
            metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
            metric_values = [
                metrics.get('accuracy', 0) * 100,
                metrics.get('precision', 0) * 100,
                metrics.get('recall', 0) * 100,
                metrics.get('f1_score', 0) * 100
            ]

            fig_bar = go.Figure(data=[go.Bar(
                x=metric_names,
                y=metric_values,
                marker=dict(
                    color=['#7C3AED', '#3B82F6', '#06B6D4', '#10B981'],
                    line=dict(width=0)
                ),
                text=[f'{v:.1f}%' for v in metric_values],
                textposition='outside',
                textfont={'size': 14, 'color': '#E2E8F0', 'family': 'Inter'}
            )])

            fig_bar.update_layout(
                title={
                    'text': 'Performance Metrics',
                    'font': {'size': 16, 'color': '#E2E8F0', 'family': 'Inter'},
                    'x': 0.5
                },
                height=350,
                margin=dict(l=40, r=40, t=60, b=40),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(
                    range=[0, 105],
                    gridcolor='rgba(148, 163, 184, 0.1)',
                    tickfont={'color': '#64748B'},
                    ticksuffix='%'
                ),
                xaxis=dict(tickfont={'color': '#94A3B8', 'size': 12}),
                font={'family': 'Inter'}
            )

            st.plotly_chart(fig_bar, use_container_width=True)

        # Training details
        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
        st.markdown("##### 🔧 Training Configuration")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="glass-card">
                <strong>📊 Dataset</strong><br>
                <span style="color: #94A3B8;">
                    Amazon Polarity<br>
                    Train: {metrics.get('train_samples', 'N/A'):,}<br>
                    Test: {metrics.get('test_samples', 'N/A'):,}
                </span>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="glass-card">
                <strong>⚙️ Model</strong><br>
                <span style="color: #94A3B8;">
                    Logistic Regression<br>
                    TF-IDF Features: {metrics.get('tfidf_features', 'N/A'):,}<br>
                    N-grams: {metrics.get('ngram_range', 'N/A')}
                </span>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="glass-card">
                <strong>⏱️ Performance</strong><br>
                <span style="color: #94A3B8;">
                    Train Time: {metrics.get('train_time_seconds', 'N/A')}s<br>
                    Sample Size: {metrics.get('sample_size', 'N/A'):,}<br>
                    Accuracy: {metrics.get('accuracy', 0)*100:.2f}%
                </span>
            </div>
            """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
