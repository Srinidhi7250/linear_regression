import streamlit as st
import joblib
import numpy as np

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# ===== LOAD CSS =====
def load_css(file_path):
    with open(file_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("styles/style.css")

# ===== LOAD MODEL =====
model = joblib.load("models/linear_model.pkl")

# ===== TITLE =====
st.markdown("<h1>🏠 House Price Predictor</h1>", unsafe_allow_html=True)

st.markdown(
    "<p>Enter details below and predict house price instantly</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ===== INPUTS =====
col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", min_value=100, step=100)
    bathrooms = st.number_input("Bathrooms", min_value=1, step=1)
    parking = st.number_input("Parking Spaces", min_value=0, step=1)

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, step=1)
    stories = st.number_input("Stories", min_value=1, step=1)

st.markdown("---")

# ===== PREDICTION =====
if st.button("🚀 Predict Price"):

    features = np.array([[area, bedrooms, bathrooms, stories, parking]])

    prediction = model.predict(features)

    st.success(f"🏡 Estimated House Price: ₹ {prediction[0]:,.2f}")