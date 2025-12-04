# app.py
"""
RadioInsight+: Reliable Sentiment + Intent (local, no heavy HF downloads)

Features:
- Sentiment: TextBlob (polarity)
- Intent: In-memory trained classifier (TF-IDF + LogisticRegression)
- Speaker parsing (Speaker: text) and per-line analysis
- CSV / JSON export
"""

import streamlit as st
from textblob import TextBlob
import re
import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
import numpy as np

st.set_page_config(page_title="RadioInsight+ (Sentiment+Intent)", layout="wide")
st.title("🎙️ RadioInsight+ — Sentiment + Intent (local & reliable)")

# -------------------------
# Helper: parse lines
# -------------------------
TIMESTAMP_RE = re.compile(r'^\s*(?:\[(?P<t>[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?)\]|\((?P<t2>[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?)\))?\s*(?P<rest>.+)$')
SPEAKER_RE = re.compile(r'^\s*(?P<speaker>[^:]{1,60}):\s*(?P<text>.+)$')

def parse_transcript(text):
    lines = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = TIMESTAMP_RE.match(ln)
        ts = None
        rest = ln
        if m:
            ts = m.group('t') or m.group('t2')
            rest = m.group('rest')
        m2 = SPEAKER_RE.match(rest)
        if m2:
            speaker = m2.group('speaker').strip()
            txt = m2.group('text').strip()
        else:
            speaker = "Unknown"
            txt = rest.strip()
        lines.append({"timestamp": ts, "speaker": speaker, "text": txt})
    return lines

# -------------------------
# Sentiment function (TextBlob)
# -------------------------
def sentiment_textblob(text):
    tb = TextBlob(text)
    pol = tb.sentiment.polarity  # -1..1
    if pol > 0.05:
        label = "Positive"
    elif pol < -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return label, round(pol, 3)

# -------------------------
# Intent classifier (train in-memory on small radio-focused examples)
# - deterministic, fast, improves with more examples
# -------------------------
def get_intent_training_data():
    # radio-style training examples per intent class
    data = [
        # Status / report
        ("We have the vehicle located at sector 4", "Status_Update"),
        ("Team Alpha reporting power outage in zone 3", "Status_Update"),
        ("Subject is stable and conscious", "Status_Update"),
        ("Traffic cleared on highway 7", "Status_Update"),
        # Request / command
        ("Requesting backup at the east entrance", "Request"),
        ("Can you send a tow truck immediately?", "Request"),
        ("Please hold position and await further instructions", "Request"),
        ("Switch to channel 2 and repeat", "Request"),
        # Technical issue
        ("We lost signal to vehicle 9", "Technical_Issue"),
        ("Antenna is down, can't transmit", "Technical_Issue"),
        ("Radio static on this frequency", "Technical_Issue"),
        ("Engine temperature rising rapidly", "Technical_Issue"),
        # Emergency / alarm
        ("There is a fire on the second floor, evacuate now", "Emergency"),
        ("Medical emergency, need ambulance", "Emergency"),
        ("Explosion reported, immediate assistance required", "Emergency"),
        # Acknowledgement / confirmation
        ("Copy that", "Ack"),
        ("Roger, understood", "Ack"),
        ("Confirmed, proceeding", "Ack"),
        # Query / question
        ("What's the ETA for the repair team?", "Question"),
        ("Did anyone see the registration number?", "Question"),
        ("Who is leading the team on site?", "Question"),
        # Misc / other
        ("Great job everyone", "Other"),
        ("That's interesting", "Other"),
        ("We'll discuss later off-air", "Other"),
    ]
    texts = [t for t, _ in data]
    labels = [l for _, l in data]
    return texts, labels

@st.cache_resource
def build_intent_pipeline():
    # train a small TF-IDF + LogisticRegression pipeline on the examples
    X_texts, y_labels = get_intent_training_data()
    le = LabelEncoder()
    y = le.fit_transform(y_labels)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1,2), min_df=1), LogisticRegression(max_iter=1000))
    pipe.fit(X_texts, y)
    return pipe, le

intent_pipe, intent_le = build_intent_pipeline()

def predict_intent(text):
    # returns label, confidence
    probs = intent_pipe.predict_proba([text])[0]
    idx = int(np.argmax(probs))
    label = intent_le.inverse_transform([idx])[0]
    confidence = float(probs[idx])
    return label, round(confidence, 3), probs

# -------------------------
# Streamlit UI
# -------------------------
st.markdown("Paste a multi-line radio transcript (use `Speaker: message`). The app will analyze each line for sentiment and intent.")

col1, col2 = st.columns([3,1])
with col1:
    transcript_input = st.text_area("Transcript", height=280, placeholder="Operator: We have a fire at the warehouse\nControl: Dispatch emergency services")
with col2:
    sample_btn = st.button("Load sample transcript")
    analyze_btn = st.button("Analyze")

if sample_btn:
    sample = """Operator: Control, we have smoke and flames in Bay 3.
Control: Copy that — send all available units immediately.
Operator: One firefighter injured, request medical team now.
Dispatcher: Ambulance dispatched, ETA 6 minutes.
Caller: The alarm is still sounding.
"""
    transcript_input = st.session_state['sample'] = sample
    st.experimental_rerun()

if analyze_btn:
    if not transcript_input or not transcript_input.strip():
        st.warning("Please paste a transcript first.")
        st.stop()

    parsed = parse_transcript(transcript_input)
    rows = []
    for p in parsed:
        text = p['text']
        sentiment_label, sentiment_score = sentiment_textblob(text)
        intent_label, intent_confidence, probs = predict_intent(text)
        rows.append({
            "timestamp": p.get("timestamp"),
            "speaker": p.get("speaker"),
            "text": text,
            "sentiment": sentiment_label,
            "sentiment_score": sentiment_score,
            "intent": intent_label,
            "intent_confidence": intent_confidence
        })

    df = pd.DataFrame(rows)
    st.success("Analysis done ✅")

    # top metrics
    colA, colB, colC = st.columns(3)
    colA.metric("Lines analyzed", len(df))
    colB.metric("Positive lines", int((df['sentiment']=="Positive").sum()))
    colC.metric("Detected emergencies", int((df['intent']=="Emergency").sum()))

    st.markdown("### Per-line results")
    st.dataframe(df, height=320)

    st.markdown("### Intent confidence distribution")
    st.bar_chart(df.set_index(df.index)['intent_confidence'])

    # Export buttons
    st.download_button("Download CSV", data=df.to_csv(index=False).encode('utf-8'), file_name="radio_analysis.csv", mime="text/csv")
    st.download_button("Download JSON", data=df.to_json(orient='records', force_ascii=False), file_name="radio_analysis.json", mime="application/json")

    # Show detected intent examples (explainability)
    st.markdown("### Example intent training data (you can add more examples in the code to improve accuracy)")
    sample_texts, sample_labels = get_intent_training_data()
    sample_df = pd.DataFrame({"text": sample_texts, "label": sample_labels})
    st.dataframe(sample_df, height=220, use_container_width=True)

else:
    st.info("Ready — paste a transcript and click Analyze.")

st.markdown("---")
st.markdown("**Notes & next steps:**\n- To improve intent accuracy, add more labeled examples in `get_intent_training_data()` in `app.py` and re-run.\n- Sentiment via TextBlob is lightweight and effective for polarity; for more nuance, consider a small transformers model if you have bandwidth.\n")
