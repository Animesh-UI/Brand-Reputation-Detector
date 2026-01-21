import os
import pandas as pd
import numpy as np
import nltk
import spacy
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.sentiment import SentimentIntensityAnalyzer

st.set_page_config(
    page_title="Brand Reputation Risk Detector",
    page_icon="",
    layout="wide"
)

DATA_DIR = "Data"
os.makedirs(DATA_DIR, exist_ok=True)

nltk.download("vader_lexicon")
nlp = spacy.load("en_core_web_sm")
sia = SentimentIntensityAnalyzer()

st.title("Brand Reputation Risk Detector")
st.markdown(
    "Analyze social media posts and reviews to detect brand reputation risks using sentiment trends."
)

st.sidebar.header("Data Upload & Filters")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

def clean_text_spacy(text):
    doc = nlp(str(text).lower())
    tokens = [
        token.lemma_
        for token in doc
        if token.is_alpha and not token.is_stop
    ]
    return " ".join(tokens)

def get_sentiment(text):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive", score
    elif score <= -0.05:
        return "Negative", score
    else:
        return "Neutral", score

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    required_cols = {"post_id", "text", "platform", "timestamp", "brand"}
    if not required_cols.issubset(df.columns):
        st.error(f"CSV must contain columns: {required_cols}")
        st.stop()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        dayfirst=True,
        errors="coerce"
    )

    if df["timestamp"].isna().sum() > 0:
        st.warning("Some timestamps were invalid and automatically handled.")

    brand_filter = st.sidebar.multiselect(
        "Select Brand",
        options=df["brand"].unique(),
        default=df["brand"].unique()
    )

    platform_filter = st.sidebar.multiselect(
        "Select Platform",
        options=df["platform"].unique(),
        default=df["platform"].unique()
    )

    date_range = st.sidebar.date_input(
        "Select Date Range",
        [
            df["timestamp"].min().date(),
            df["timestamp"].max().date()
        ]
    )

    df = df[
        (df["brand"].isin(brand_filter)) &
        (df["platform"].isin(platform_filter)) &
        (df["timestamp"].dt.date >= date_range[0]) &
        (df["timestamp"].dt.date <= date_range[1])
    ]

    df["clean_text"] = df["text"].apply(clean_text_spacy)

    df[["sentiment", "sentiment_score"]] = df["clean_text"].apply(
        lambda x: pd.Series(get_sentiment(x))
    )

    df["negative_flag"] = (df["sentiment"] == "Negative").astype(int)
    df["risk_score"] = abs(df["sentiment_score"]) * df["negative_flag"] * 10

    st.subheader("Parsed Dataset Preview")

    with st.expander("View parsed and filtered dataset"):
        display_cols = [
            "post_id",
            "brand",
            "platform",
            "timestamp",
            "text",
            "clean_text",
            "sentiment",
            "sentiment_score",
            "risk_score"
        ]

        st.dataframe(
            df[display_cols],
            use_container_width=True
        )

        parsed_csv = df[display_cols].to_csv(index=False)
        st.download_button(
            "Download Parsed Dataset",
            parsed_csv,
            "parsed_dataset.csv",
            "text/csv"
        )

    total_posts = len(df)
    negative_pct = (df["negative_flag"].sum() / total_posts) * 100 if total_posts else 0
    avg_sentiment = df["sentiment_score"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Posts", total_posts)
    col2.metric("Negative Sentiment %", f"{negative_pct:.1f}%")
    col3.metric("Average Sentiment Score", f"{avg_sentiment:.2f}")

    st.divider()

    daily_stats = df.groupby(df["timestamp"].dt.date).agg(
        total_posts=("post_id", "count"),
        negative_posts=("negative_flag", "sum"),
        avg_sentiment=("sentiment_score", "mean")
    ).reset_index()

    daily_stats["negative_ratio"] = (
        daily_stats["negative_posts"] / daily_stats["total_posts"]
    )

    def risk_level(r):
        if r > 0.6:
            return "High"
        elif r > 0.3:
            return "Medium"
        return "Low"

    daily_stats["risk_level"] = daily_stats["negative_ratio"].apply(risk_level)

    st.subheader("Sentiment Overview")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        sns.countplot(data=df, x="sentiment", ax=ax)
        ax.set_title("Sentiment Distribution")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.lineplot(
            data=df,
            x="timestamp",
            y="sentiment_score",
            marker="o",
            ax=ax
        )
        ax.set_title("Sentiment Trend Over Time")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sentiment Score")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    st.subheader("Daily Risk Levels Overview")

    if not daily_stats.empty:
        risk_counts = daily_stats["risk_level"].value_counts().reindex(
            ["Low", "Medium", "High"], fill_value=0
        )

        col1, col2 = st.columns([1, 2])

        with col1:
            st.metric("Low Risk Days", risk_counts["Low"])
            st.metric("Medium Risk Days", risk_counts["Medium"])
            st.metric("High Risk Days", risk_counts["High"])

            if risk_counts["High"] > 0:
                st.error("High risk days detected.")
            else:
                st.success("No high risk days detected.")

        with col2:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.pie(
                risk_counts.values,
                labels=risk_counts.index,
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"edgecolor": "white"}
            )
            ax.set_title("Risk Level Distribution")
            st.pyplot(fig)

    st.subheader("Daily Risk Report")

    report_path = os.path.join(DATA_DIR, "daily_risk_report.csv")
    daily_stats.to_csv(report_path, index=False)

    st.dataframe(daily_stats)

    with open(report_path, "rb") as file:
        st.download_button(
            "Download Risk Report",
            file,
            "daily_risk_report.csv",
            "text/csv"
        )

    st.success(f"Report saved in {report_path}")

else:
    st.info("Upload a CSV file from the sidebar to begin analysis.")
