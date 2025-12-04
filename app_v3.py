# app_v3.py
"""
RadioInsight+ (v3)
Enhanced NLP Analysis with 5 features:
Emotion | Intent | Urgency | Clarity | Topic Modeling
"""

import streamlit as st
import pandas as pd
import re
import json
from textblob import TextBlob
import spacy
from collections import Counter
import numpy as np

# Optional ML
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

try:
    from transformers import pipeline
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False


# ------------------------------
# Load models
# ------------------------------
@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

nlp = load_spacy()

@st.cache_resource
def load_hf_pipelines():
    models = {"emotion": None, "intent": None}
    if not HF_AVAILABLE:
        return models
    try:
        models["emotion"] = pipeline("text-classification", model="bhadresh-savani/distilbert-base-uncased-emotion")
    except:
        pass
    try:
        models["intent"] = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    except:
        pass
    return models

models = load_hf_pipelines()


# ------------------------------
# Predefined keyword maps
# ------------------------------
INTENT_KEYWORDS = {
    "Command": ["do this", "start", "go to", "deploy", "activate", "move", "check", "report", "investigate"],
    "Status_Update": ["arrived", "confirmed", "status", "ready", "standby", "located", "complete", "on site"],
    "Request": ["need", "please", "send", "require", "request", "can you", "ask"],
    "Emergency": ["fire", "injured", "mayday", "emergency", "critical", "collapse", "evacuate", "help"],
    "Confirmation": ["roger", "copy", "affirmative", "confirmed", "received", "understood"],
    "Question": ["what", "who", "when", "where", "how", "?", "any update"],
    "Technical_Issue": ["signal", "connection", "offline", "battery", "device", "system", "error", "broken"],
    "Other": []
}


def classify_intent(text):
    text_low = text.lower()
    scores = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        score = sum(text_low.count(k) for k in keywords)
        scores[intent] = score
    best_intent = max(scores, key=scores.get)
    if scores[best_intent] == 0:
        return "Other"
    return best_intent


# ------------------------------
# Emotion fallback
# ------------------------------
EMOTION_WORDS = {
    "joy": ["happy", "joy", "good", "great", "success", "excellent"],
    "anger": ["angry", "furious", "hate", "mad", "rage"],
    "sadness": ["sad", "sorry", "loss", "cry", "hurt"],
    "fear": ["scared", "worried", "afraid", "nervous"],
    "surprise": ["wow", "unexpected", "amazing", "shock"]
}


def emotion_fallback(text):
    text = text.lower()
    scores = {emo: sum(text.count(w) for w in words) for emo, words in EMOTION_WORDS.items()}
    emo = max(scores, key=scores.get)
    return emo if scores[emo] > 0 else "neutral"


# ------------------------------
# Urgency score
# ------------------------------
def urgency_score(text):
    text_low = text.lower()
    if any(k in text_low for k in ["emergency", "fire", "injured", "now", "critical", "immediately"]):
        return "High"
    elif any(k in text_low for k in ["soon", "priority", "prepare", "asap", "expected"]):
        return "Medium"
    return "Low"


# ------------------------------
# Clarity and keyword extraction
# ------------------------------
def clarity_score(text):
    doc = nlp(text)
    words = [token.text for token in doc if token.is_alpha]
    filler = ["uh", "um", "like", "you know"]
    filler_count = sum(text.lower().count(f) for f in filler)
    if len(words) == 0:
        return 0.0
    score = max(0, 1 - filler_count / len(words))
    return round(score, 2)


def extract_keywords(text, top_n=5):
    doc = nlp(text)
    nouns = [token.lemma_ for token in doc if token.pos_ in ["NOUN", "PROPN"] and not token.is_stop]
    freq = Counter(nouns)
    return [w for w, _ in freq.most_common(top_n)]


# ------------------------------
# Topic Modeling
# ------------------------------
def topic_modeling(texts, num_topics=3):
    if not SKLEARN_AVAILABLE or len(texts) < 3:
        return ["General"] * len(texts)
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)
    kmeans = KMeans(n_clusters=min(num_topics, len(texts)), random_state=0, n_init=10)
    labels = kmeans.fit_predict(X)
    return [f"Topic_{i}" for i in labels]


# ------------------------------
# UI
# ------------------------------
st.set_page_config(page_title="RadioInsight+ v3", layout="wide")
st.title("🎯 RadioInsight+ v3 — Multi-Feature NLP Analyzer")
st.markdown("Enhanced with Topic Modeling + Improved Intent Classification")

input_text = st.text_area("Paste radio transcript (Speaker: message)", height=280)

if st.button("Analyze 🚀"):
    if not input_text.strip():
        st.warning("Please paste transcript first.")
        st.stop()

    lines = [ln.strip() for ln in input_text.split("\n") if ln.strip()]
    data = []

    for line in lines:
        # Extract speaker if present
        speaker = "Unknown"
        text = line
        if ":" in line:
            parts = line.split(":", 1)
            speaker, text = parts[0].strip(), parts[1].strip()

        # Emotion
        if models["emotion"]:
            try:
                emo_res = models["emotion"](text)[0]
                emotion = emo_res["label"]
            except:
                emotion = emotion_fallback(text)
        else:
            emotion = emotion_fallback(text)

        # Sentiment
        sentiment = TextBlob(text).sentiment.polarity

        # Intent
        intent = classify_intent(text)

        # Urgency
        urgency = urgency_score(text)

        # Clarity
        clarity = clarity_score(text)

        # Keywords
        keywords = extract_keywords(text)

        data.append({
            "Speaker": speaker,
            "Text": text,
            "Emotion": emotion,
            "Intent": intent,
            "Urgency": urgency,
            "Clarity": clarity,
            "Sentiment": round(sentiment, 2),
            "Keywords": ", ".join(keywords)
        })

    df = pd.DataFrame(data)

    # Topic Modeling
    topics = topic_modeling(df["Text"].tolist(), num_topics=3)
    df["Topic"] = topics

    st.success("✅ Analysis Complete")

    st.dataframe(df, height=400)

    st.download_button("📥 Download CSV", df.to_csv(index=False), file_name="radioinsight_analysis_v3.csv")

    st.markdown("### 🔍 Insights")
    c1, c2, c3 = st.columns(3)
    c1.metric("Messages", len(df))
    c2.metric("Avg Clarity", f"{df['Clarity'].mean():.2f}")
    c3.metric("High Urgency Count", (df["Urgency"] == "High").sum())

    st.markdown("### 📊 Distributions")
    st.bar_chart(df["Intent"].value_counts())
    st.bar_chart(df["Topic"].value_counts())
