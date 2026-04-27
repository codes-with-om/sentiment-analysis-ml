import streamlit as st
import joblib
import re

# load model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf.pkl")

# cleaning function (same as training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# UI
st.title("🎬 Sentiment Analysis App")

user_input = st.text_area("Enter your review:")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]

    if pred == "positive":
        st.success("😊 Positive Review")
    else:
        st.error("😡 Negative Review")