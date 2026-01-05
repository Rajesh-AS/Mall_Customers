import streamlit as st
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️")

st.title("🛍️ Mall Customers Segmentation")
st.write("K-Means Clustering based on Income and Spending Score")

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "kmeans_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

# Load model
try:
    kmeans = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    st.success("✅ Model loaded successfully")
except Exception as e:
    st.error(f"❌ Error loading model files: {e}")
    st.stop()

# User inputs
income = st.number_input("Annual Income (k$)", 10, 150, 50)
spending = st.number_input("Spending Score (1-100)", 1, 100, 50)

if st.button("Predict Cluster"):
    input_data = np.array([[income, spending]])
    input_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_scaled)[0]

    st.success(f"🧠 Customer belongs to Cluster: {cluster}")

    # Plot visualization
    centers = scaler.inverse_transform(kmeans.cluster_centers_)

    fig, ax = plt.subplots()
    ax.scatter(centers[:, 0], centers[:, 1], c="red", s=200, marker="X", label="Cluster Centers")
    ax.scatter(income, spending, c="blue", s=100, label="Customer")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")
    ax.legend()
    st.pyplot(fig)
