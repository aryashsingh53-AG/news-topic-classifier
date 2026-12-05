import os
import subprocess
import sys

import joblib
import streamlit as st

MODEL_PATH = "models/model.joblib"

st.title("News Topic Classifier")
st.write("Paste any news/article text and the model predicts its topic.")


@st.cache_resource
def load_model():
    # If the model file is missing (e.g. on Streamlit Cloud), train it first.
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Training model for the first time..."):
            subprocess.run([sys.executable, "train.py"], check=True)
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["labels"]


pipe, labels = load_model()

text = st.text_area("Article text", height=200)
if st.button("Classify") and text.strip():
    pred = pipe.predict([text])[0]
    st.success(f"Predicted topic: **{labels[pred]}**")
