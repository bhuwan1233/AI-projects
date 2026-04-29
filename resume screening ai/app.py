"""
Streamlit app for AI Resume Screening System.

Run:
    streamlit run app.py
"""

from pathlib import Path
import re
import string
import joblib
import streamlit as st


MODEL_PATH = Path("models/resume_model.pkl")
VECTORIZER_PATH = Path("models/tfidf_vectorizer.pkl")


def clean_text(text: str) -> str:
    """Clean resume text."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_model():
    """Load saved ML model and vectorizer."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="centered"
)

st.title("📄 AI Resume Screening System")
st.write(
    "Paste resume text below and the model will predict the most suitable job category."
)

model, vectorizer = load_model()

if model is None or vectorizer is None:
    st.error("Model files not found. Please run `python train_model.py` first.")
    st.stop()

resume_text = st.text_area(
    "Paste Resume Text",
    height=220,
    placeholder="Example: Python, machine learning, pandas, numpy, scikit-learn..."
)

if st.button("Predict Job Category"):
    if not resume_text.strip():
        st.warning("Please paste resume text first.")
    else:
        cleaned_text = clean_text(resume_text)
        vectorized_text = vectorizer.transform([cleaned_text])

        prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]
        confidence = probabilities.max() * 100

        st.success(f"Predicted Category: {prediction}")
        st.info(f"Confidence Score: {confidence:.2f}%")

        st.subheader("Category Confidence")
        category_scores = {
            category: round(score * 100, 2)
            for category, score in zip(model.classes_, probabilities)
        }
        st.bar_chart(category_scores)

st.markdown("---")
st.caption("Built using Python, NLP, Scikit-learn, and Streamlit.")
