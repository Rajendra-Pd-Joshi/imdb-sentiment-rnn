import os
import re
import streamlit as st
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

st.set_page_config(page_title="IMDb Sentiment Classifier", page_icon="🎬", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "simple_rnn_imdb.h5")

@st.cache_resource
def load_resources():
    model = load_model(MODEL_PATH)
    word_index = imdb.get_word_index()
    return model, word_index

model, word_index = load_resources()

def preprocess_text(text, max_features=10000, max_len=500):
    cleaned_text = re.sub(r"[^\w\s]", "", text.lower())
    words = cleaned_text.split()

    encoded_review = []
    for word in words:
        idx = word_index.get(word)
        if idx is not None and (idx + 3) < max_features:
            encoded_review.append(idx + 3)
        else:
            encoded_review.append(2)

    return sequence.pad_sequences([encoded_review], maxlen=max_len)

st.title("🎬 IMDb Movie Review Sentiment Analysis")
st.markdown("Classify movie reviews as **Positive** or **Negative** using a Simple RNN trained on the IMDb dataset.")

user_input = st.text_area(
    "Enter a movie review:",
    height=150,
    placeholder="Example: The cinematography was breathtaking and the performances were unforgettable."
)

if st.button("Classify Sentiment", type="primary"):
    if user_input.strip():
        with st.spinner("Analyzing sentiment..."):
            preprocessed_input = preprocess_text(user_input)
            prediction = model.predict(preprocessed_input, verbose=0)
            score = float(prediction[0][0])
            sentiment = "Positive" if score > 0.5 else "Negative"

        if sentiment == "Positive":
            st.success(f"**Prediction:** {sentiment} 😊")
        else:
            st.error(f"**Prediction:** {sentiment} 😞")

        st.metric(label="Confidence Score (0 = Negative, 1 = Positive)", value=f"{score:.4f}")
    else:
        st.warning("Please enter a movie review before classifying.")
