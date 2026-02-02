import streamlit as st
import numpy as np
import joblib

# ================= LOAD SAVED FILES =================
lr_model = joblib.load("lr_model.pkl")          # Without PCA
lr_pca_model = joblib.load("lr_pca_model.pkl")  # With PCA
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

# ================= APP TITLE =================
st.title("🍷 Wine Classification using ML")
st.write("Compare predictions using Logistic Regression **with and without PCA**")

st.header("Enter Wine Chemical Properties")

# ================= USER INPUT FIELDS =================
alcohol = st.number_input("Alcohol", value=13.0)
malic_acid = st.number_input("Malic Acid", value=2.0)
ash = st.number_input("Ash", value=2.3)
alcalinity = st.number_input("Alcalinity of Ash", value=20.0)
magnesium = st.number_input("Magnesium", value=100.0)
total_phenols = st.number_input("Total Phenols", value=2.0)
flavanoids = st.number_input("Flavanoids", value=2.0)
nonflavanoid_phenols = st.number_input("Nonflavanoid Phenols", value=0.3)
proanthocyanins = st.number_input("Proanthocyanins", value=1.5)
color_intensity = st.number_input("Color Intensity", value=5.0)
hue = st.number_input("Hue", value=1.0)
od280 = st.number_input("OD280/OD315 of Diluted Wines", value=3.0)
proline = st.number_input("Proline", value=700.0)

# ================= PREDICTION =================
if st.button("Predict Wine Class"):

    # Arrange input into array
    input_data = np.array([[alcohol, malic_acid, ash, alcalinity, magnesium,
                            total_phenols, flavanoids, nonflavanoid_phenols,
                            proanthocyanins, color_intensity, hue, od280, proline]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction WITHOUT PCA
    pred_normal = lr_model.predict(input_scaled)[0]

    # Prediction WITH PCA
    input_pca = pca.transform(input_scaled)
    pred_pca = lr_pca_model.predict(input_pca)[0]

    # ================= OUTPUT =================
    st.subheader("🔍 Prediction Results")
    st.success(f"Prediction without PCA: **Wine Class {pred_normal}**")
    st.info(f"Prediction with PCA: **Wine Class {pred_pca}**")

    if pred_normal == pred_pca:
        st.write("✅ Both models agree on the prediction.")
    else:
        st.write("⚠ Models gave different predictions. PCA reduces dimensionality, which may slightly affect results.")
