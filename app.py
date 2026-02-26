import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Page Configuration ---
st.set_page_config(page_title="Crop Recommender", layout="centered", page_icon="🌱")

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #2e7d32;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        border: none;
    }
    .prediction-card {
        padding: 20px;
        background-color: #ffffff;
        border-radius: 15px;
        border-left: 5px solid #2e7d32;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Header Section ---
st.title("🌱 Crop Recommendation System")
st.markdown("Enter the soil and environmental parameters below to get the best crop recommendation.")

# --- Logic Constants (Your Original Logic) ---
feature_columns = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
feature_info = {
    "N": ("🧪 Nitrogen (N)", 0, 200, "kg/ha"),
    "P": ("🧪 Phosphorus (P)", 0, 100, "kg/ha"),
    "K": ("🧪 Potassium (K)", 0, 400, "kg/ha"),
    "temperature": ("🌡️ Temperature", -10.0, 50.0, "°C"),
    "humidity": ("💧 Humidity", 0.0, 100.0, "%"),
    "ph": ("🧪 pH Level", 0.0, 14.0, ""),
    "rainfall": ("🌧️ Rainfall", 0.0, 500.0, "mm"),
}

# --- Input UI ---
inputs = {}

# Using a container with a border for a cleaner look
with st.container(border=True):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### **Soil Nutrients**")
        for feature in feature_columns[:3]: # N, P, K
            name, min_val, max_val, unit = feature_info[feature]
            inputs[feature] = st.number_input(f"{name} ({unit})", min_value=float(min_val), max_value=float(max_val), value=float((min_val + max_val) / 2), step=0.1)

    with col2:
        st.markdown("#### **Environment**")
        for feature in feature_columns[3:]: # Temp, Hum, pH, Rain
            name, min_val, max_val, unit = feature_info[feature]
            label = f"{name} ({unit})" if unit else name
            inputs[feature] = st.number_input(label, min_value=float(min_val), max_value=float(max_val), value=float((min_val + max_val) / 2), step=0.1)

st.markdown("<br>", unsafe_allow_html=True) # Spacing

# --- Prediction Logic ---
if st.button("🌾 Get Crop Recommendation", type="primary"):
    input_df = pd.DataFrame([inputs])[feature_columns]

    try:
        rf_model = joblib.load("rf_170.pkl")
        le = joblib.load("label_encoder.pkl")
        rf_prediction = rf_model.predict(input_df)

        if hasattr(le, "classes_"):
            rf_result = (
                le.classes_[rf_prediction[0]]
                if isinstance(rf_prediction[0], (int, np.integer))
                else rf_prediction[0]
            )
        else:
            rf_result = rf_prediction[0]

        # --- Beautiful Result Display ---
        st.markdown("---")
        st.subheader("Results")
        st.markdown(f"""
            <div class="prediction-card">
                <h2 style='color: #2e7d32; margin: 0;'>Recommended Crop:</h2>
                <h1 style='text-transform: uppercase;'>{rf_result}</h1>
            </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📊 View Detailed Input Summary"):
            st.dataframe(input_df.style.highlight_max(axis=0), use_container_width=True)

    except FileNotFoundError:
        st.error("🚨 **Model Error:** The model files (`rf_170.pkl` or `label_encoder.pkl`) were not found in the directory.")
    except Exception as e:
        st.error(f"🚨 **An unexpected error occurred:** {e}")

# --- Footer ---
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; padding: 20px;'>
        <small>Precision Agriculture Model: <b>Random Forest (rf_170)</b></small><br>
        <small>Inputs: NPK, Climate, and Soil Acidity</small>
    </div>
    """,
    unsafe_allow_html=True,
)