import joblib
import streamlit as st

st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="💬",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("vectorizer.joblib")
    model = joblib.load("emotion_model.joblib")
    emotion_numbers = joblib.load("emotion_labels.joblib")
    return vectorizer, model, emotion_numbers

vectorizer, model, emotion_numbers = load_artifacts()
id_to_emotion = {number: emotion for emotion, number in emotion_numbers.items()}

st.title("💬 Emotion Classifier")
st.caption("Enter a sentence to see which emotion the model predicts.")

text = st.text_area("Your sentence", placeholder="Example: I’m excited about learning something new!")

if st.button("Predict emotion", type="primary"):
    if text.strip():
        text_vector = vectorizer.transform([text])
        prediction = model.predict(text_vector)[0]
        emotion = id_to_emotion.get(prediction, str(prediction))
        st.success(f"Predicted emotion: **{emotion.title()}**")
    else:
        st.warning("Please enter a sentence first.")