
import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="📰",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
}

h1 {
    color: #172554;
    font-weight: 800;
}

.stButton>button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}

.stTextArea textarea {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
model_path = "model/fake_news_model.pkl"

st.title("📰 Fake News Detection Using AI")
st.write("Check a news article using our machine learning model.")

if not os.path.exists(model_path):
    st.error("Model not found. Please train the model first.")
    st.stop()

model = joblib.load(model_path)

# User input
news = st.text_area(
    "Enter your news article:",
    height=200,
    placeholder="Paste your news article here..."
)

# Prediction
if st.button("Detect News"):
    if len(news.strip()) < 30:
        st.warning("Please enter a longer news article.")
    else:
        prediction = model.predict([news])[0]

        st.subheader("Prediction Result")

        if prediction == 0:
            st.error("⚠️ Model Prediction: FAKE NEWS")
        else:
            st.success("✅ Model Prediction: REAL NEWS")

        st.info(
            "This is an educational machine learning prediction, "
            "not an independent verification of the news."
        )
