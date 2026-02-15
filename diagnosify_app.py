import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

# --- Theme CSS ---
def set_theme(dark_mode):
    if dark_mode:
        st.markdown("""
        <style>
        body, .stApp { background-color: #181f2a; color: #e0e6f0; }
        .stButton>button { background: linear-gradient(90deg, #1976d2 0%, #512da8 100%); color: #fff; border: none; }
        .stMultiSelect>div>div>div { background: #232c3b; color: #e0e6f0; }
        .stTextInput>div>div>input { background: #232c3b; color: #e0e6f0; }
        .stSelectbox>div>div>div { background: #232c3b; color: #e0e6f0; }
        .diagnosify-title { color: #64b5f6; font-weight: bold; font-size: 2.6em; letter-spacing: 2px; }
        .diagnosify-card { background: #232c3b; border-radius: 12px; padding: 1.2em; box-shadow: 0 2px 12px #0003; }
        .diagnosify-top { color: #ffd54f; font-weight: bold; }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        body, .stApp { background-color: #f7fafd; color: #1a2636; }
        .stButton>button { background: linear-gradient(90deg, #2196f3 0%, #a23b72 100%); color: #fff; border: none; }
        .stMultiSelect>div>div>div { background: #fff; color: #1a2636; }
        .stTextInput>div>div>input { background: #fff; color: #1a2636; }
        .stSelectbox>div>div>div { background: #fff; color: #1a2636; }
        .diagnosify-title { color: #1976d2; font-weight: bold; font-size: 2.6em; letter-spacing: 2px; }
        .diagnosify-card { background: #e3f2fd; border-radius: 12px; padding: 1.2em; box-shadow: 0 2px 12px #0001; }
        .diagnosify-top { color: #f18f01; font-weight: bold; }
        </style>
        """, unsafe_allow_html=True)

# --- Sidebar theme toggle ---
st.sidebar.title("Diagnosify Settings")
dark_mode = st.sidebar.checkbox("🌙 Dark Mode", value=False)
set_theme(dark_mode)

st.markdown("<div class='diagnosify-title'>Diagnosify</div>", unsafe_allow_html=True)
st.markdown(
    "<div style='font-size:1.2em; margin-bottom:1em;'>AI-powered Symptom Checker. "
    "Select your symptoms and click <b>Predict Disease</b> to see likely conditions.</div>",
    unsafe_allow_html=True
)

# --- Load model and data ---
@st.cache_resource
def load_model_and_data():
    model = joblib.load("symptom_rf_model.pkl")
    le = joblib.load("label_encoder.pkl")
    df = pd.read_csv("disease_symptom_dataset_2023.csv")
    symptom_list = df.columns.drop('disease').tolist()
    return model, le, symptom_list

if not (os.path.exists("symptom_rf_model.pkl") and os.path.exists("label_encoder.pkl") and os.path.exists("disease_symptom_dataset_2023.csv")):
    st.error("Please ensure 'symptom_rf_model.pkl', 'label_encoder.pkl', and 'disease_symptom_dataset_2023.csv' are in this directory.")
    st.stop()

model, le, symptom_list = load_model_and_data()

# --- Multi-select search box ---
selected_symptoms = st.multiselect(
    "Type to search and select symptoms (multiple allowed):",
    options=symptom_list
)

# --- Prediction ---
if st.button("Predict Disease"):
    if not selected_symptoms:
        st.warning("Please select at least one symptom.")
    else:
        input_vector = [1 if s in selected_symptoms else 0 for s in symptom_list]
        pred = model.predict([input_vector])
        pred_prob = model.predict_proba([input_vector])[0]
        disease = le.inverse_transform(pred)[0]
        confidence = np.max(pred_prob) * 100

        st.markdown(
            f"<div class='diagnosify-card'>"
            f"<span style='font-size:1.3em; font-weight:bold;'>Predicted Disease:</span><br>"
            f"<span style='font-size:1.5em;'>{disease}</span><br>"
            f"<span style='font-size:1.1em;'>Confidence: <b>{confidence:.1f}%</b></span>"
            "</div>",
            unsafe_allow_html=True
        )

        # Show top 3 predictions
        top3_idx = np.argsort(pred_prob)[::-1][:3]
        st.markdown("<b>Top 3 Likely Diseases:</b>", unsafe_allow_html=True)
        for idx in top3_idx:
            st.markdown(
                f"<span class='diagnosify-top'>{le.inverse_transform([idx])[0]}</span> "
                f"({pred_prob[idx]*100:.1f}%)",
                unsafe_allow_html=True
            )

st.markdown("""
---
<small style='color:gray;'>This tool is for informational purposes only and does not replace professional medical advice.<br>
If you have a medical emergency, call your local emergency number.</small>
""", unsafe_allow_html=True)
