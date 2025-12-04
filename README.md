# RadioInsight+ (light) - Downloadable package

## Quickstart

1. Create & activate a virtual environment (Windows PowerShell example):
```
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:
```
pip install -r requirements.txt
python -m textblob.download_corpora
python -m spacy download en_core_web_sm
```

3. Run the app:
```
streamlit run app.py
```

Open http://localhost:8501 in your browser.

Notes:
- This lightweight edition uses TextBlob + spaCy and simple rule-based methods. It avoids heavy HuggingFace downloads.
- For higher-quality models, consider enabling transformers and larger models when network and disk are available.
