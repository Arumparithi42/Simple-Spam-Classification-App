import os
import pickle
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Requirements"


def load_models():
    vectorizer_path = MODEL_DIR / "vectorizer_filename.pkl"
    model_path = MODEL_DIR / "model_filename.pkl"

    if not vectorizer_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"Required model files not found. Expected: {vectorizer_path} and {model_path}"
        )

    with vectorizer_path.open("rb") as f:
        vect_model = pickle.load(f)
    with model_path.open("rb") as f:
        loaded_model = pickle.load(f)
    return vect_model, loaded_model


def main():
    st.title("Simple Spam Classification App")

    try:
        vect_model, loaded_model = load_models()
    except Exception as e:
        st.error(f"Failed to load the model files: {e}")
        st.stop()

    user_input = st.text_area("Enter sentences (one per line):")

    if st.button("Predict"):
        sentences = [s.strip() for s in user_input.splitlines() if s.strip()]
        if not sentences:
            st.info("Please enter at least one sentence.")
            st.stop()

        predictions = []
        for sentence in sentences:
            X = vect_model.transform([sentence])
            prediction = loaded_model.predict(X.toarray())
            predictions.append(prediction[0])

        st.write("Predicted classes")
        for sentence, prediction in zip(sentences, predictions):
            st.write(f"Input: {sentence}    |   Predicted class: {prediction}")
    else:
        st.write("Please Enter Sentences")


if __name__ == "__main__":
    main()