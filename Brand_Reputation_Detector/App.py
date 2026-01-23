import os
import pandas as pd
import numpy as np
import nltk
import spacy
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from nltk.sentiment import SentimentIntensityAnalyzer

#CONFIGURATION
st.set_page_config(
    page_title="Brand Reputation Risk Detector",
    layout="wide"
)

DATA_DIR = "Data"
os.makedirs(DATA_DIR, exist_ok=True)

nltk.download("stopwords")
nltk.download("vader_lexicon")
nlp = spacy.load("en_core_web_sm")
sia = SentimentIntensityAnalyzer()

#HEADER
st.markdown(
    """
    <h1 style='text-align:center;'>Brand Reputation Risk Detector</h1>
    <p style='text-align:center;color:gray;'>
    NLP and Machine Learning based brand reputation risk monitoring system
    </p>
    """,
    unsafe_allow_html=True
)

#SIDEBAR 
st.sidebar.header("Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.subheader("Expected CSV Columns")
st.sidebar.code("post_id\ntext\nplatform\ntimestamp\nbrand")

#TEXT CLEANING
def clean_text(text):
    doc = nlp(str(text).lower())
    return " ".join(
        token.lemma_ for token in doc
        if token.is_alpha and not token.is_stop
    )

def vader_label(text):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"

SENTIMENT_WEIGHT = {"Positive": -1, "Neutral": 0, "Negative": 2}

#MAIN APP
if uploaded_file:

    df = pd.read_csv(uploaded_file)

    required_cols = {"post_id", "text", "platform", "timestamp", "brand"}
    if not required_cols.issubset(df.columns):
        st.error(f"CSV must contain columns: {required_cols}")
        st.stop()

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df.dropna(subset=["timestamp"], inplace=True)

    #FILTERS
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")

    brand_filter = st.sidebar.multiselect("Brand", df["brand"].unique(), df["brand"].unique())
    platform_filter = st.sidebar.multiselect("Platform", df["platform"].unique(), df["platform"].unique())
    date_range = st.sidebar.date_input(
        "Date Range",
        [df["timestamp"].min().date(), df["timestamp"].max().date()]
    )

    df = df[
        (df["brand"].isin(brand_filter)) &
        (df["platform"].isin(platform_filter)) &
        (df["timestamp"].dt.date.between(date_range[0], date_range[1]))
    ]

    #NLP
    df["clean_text"] = df["text"].apply(clean_text)
    pseudo_labels = df["clean_text"].apply(vader_label)

    #TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    X = vectorizer.fit_transform(df["clean_text"])

    #ML MODELS
    lr = LogisticRegression(max_iter=1000)
    nb = MultinomialNB()
    svm = LinearSVC()

    lr.fit(X, pseudo_labels)
    nb.fit(X, pseudo_labels)
    svm.fit(X, pseudo_labels)

    preds = pd.DataFrame({
        "Logistic Regression": lr.predict(X),
        "Naive Bayes": nb.predict(X),
        "SVM": svm.predict(X)
    })

    # ---------------- ML ANALYSIS ----------------
    st.markdown("## Machine Learning Model Analysis")

    col1, col2, col3, col4 = st.columns(4)

    agreement = preds.nunique(axis=1)
    confidence_score = (agreement == 1).mean() * 100

    col1.metric("Models Used", "3")
    col2.metric("Full Agreement (%)", f"{confidence_score:.1f}")
    col3.metric("Disagreement Cases", (agreement > 1).sum())
    col4.metric("Total Predictions", len(preds))

    # Model-wise distribution
    model_dist = preds.apply(pd.Series.value_counts).fillna(0)

    fig, ax = plt.subplots(figsize=(8, 4))
    model_dist.T.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Model-wise Sentiment Prediction Distribution")
    ax.set_xlabel("Model")
    ax.set_ylabel("Prediction Count")
    st.pyplot(fig)

    # ---------------- ENSEMBLE ----------------
    df["sentiment"] = preds.mode(axis=1)[0]
    df["sentiment_score"] = df["sentiment"].map(SENTIMENT_WEIGHT)

    df["ensemble_confidence"] = np.where(agreement == 1, "High", "Medium")

    # ---------------- RISK ENGINE ----------------
    df = df.sort_values("timestamp")
    df["date"] = df["timestamp"].dt.date

    df["rolling_avg"] = df["sentiment_score"].rolling(7, min_periods=1).mean()
    baseline = df["sentiment_score"].mean()
    std_dev = df["sentiment_score"].std()

    df["negative_spike"] = df["sentiment_score"] > df["rolling_avg"] + 1.5
    df["anomaly"] = abs(df["sentiment_score"] - baseline) > std_dev

    df["risk_level"] = np.where(
        df["negative_spike"] & df["anomaly"], "High",
        np.where(df["sentiment_score"] > baseline, "Medium", "Low")
    )

    df["alert"] = np.where(df["risk_level"] == "High",
                            "Potential reputation threat detected",
                            "Normal")

    # ---------------- GLOBAL METRICS ----------------
    st.markdown("## Overall System Metrics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Posts", len(df))
    c2.metric("Negative Sentiment (%)", f"{(df['sentiment']=='Negative').mean()*100:.1f}")
    c3.metric("Average Sentiment Score", f"{df['sentiment_score'].mean():.2f}")
    c4.metric("High Risk Alerts", (df["risk_level"] == "High").sum())

    # ---------------- AGGREGATES ----------------
    daily_sentiment = df.groupby("date")["sentiment_score"].mean().reset_index()
    risk_timeline = df.groupby("date")["risk_level"].value_counts().unstack(fill_value=0)
    platform_sentiment = df.groupby(["platform", "sentiment"]).size().unstack(fill_value=0)

    # ---------------- TABS ----------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Sentiment Overview",
        "Sentiment Trend",
        "Risk Timeline",
        "Platform Analysis",
        "Data View"
    ])

    # -------- Sentiment Overview --------
    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Positive", (df["sentiment"]=="Positive").sum())
        c2.metric("Neutral", (df["sentiment"]=="Neutral").sum())
        c3.metric("Negative", (df["sentiment"]=="Negative").sum())

        fig, ax = plt.subplots(figsize=(6,4))
        sns.countplot(data=df, x="sentiment", order=["Positive","Neutral","Negative"], ax=ax)
        ax.set_title("Sentiment Distribution")
        st.pyplot(fig)

    # -------- Trend --------
    with tab2:
        fig, ax = plt.subplots(figsize=(10,4))
        sns.lineplot(data=daily_sentiment, x="date", y="sentiment_score", marker="o", ax=ax)
        ax.axhline(baseline, linestyle="--", label="Baseline")
        ax.legend()
        ax.set_title("Daily Average Sentiment Trend")
        st.pyplot(fig)

    # -------- Risk Timeline --------
    with tab3:
        fig, ax = plt.subplots(figsize=(10,4))
        risk_timeline.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Risk Level Timeline")
        st.pyplot(fig)

    # -------- Platform Analysis --------
    with tab4:
        fig, ax = plt.subplots(figsize=(8,5))
        platform_sentiment.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Platform-wise Sentiment Distribution")
        st.pyplot(fig)

    # -------- Data --------
    with tab5:
        st.dataframe(df, use_container_width=True)

        export_cols = [
            "post_id","brand","platform","timestamp",
            "text","sentiment","ensemble_confidence",
            "risk_level","alert"
        ]

        st.download_button(
            "Download Risk Report",
            df[export_cols].to_csv(index=False),
            "brand_risk_report.csv",
            "text/csv"
        )

    st.success("Brand reputation risk analysis completed successfully.")

else:
    st.info("Upload a CSV file from the sidebar to begin analysis.")
