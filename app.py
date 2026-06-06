import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# -------------------------
# PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# -------------------------

st.set_page_config(
    page_title="Bangalore House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# -------------------------
# BANNER IMAGE
# -------------------------

try:
    st.image(
    "assets/house_banner.jpg"
)
except:
    pass

# -------------------------
# LOAD MODEL
# -------------------------

model = joblib.load("models/house_price_model.pkl")

with open("models/columns.json", "r") as f:
    data_columns = json.load(f)["data_columns"]

# -------------------------
# TITLE
# -------------------------

st.markdown("""
# 🏠 Bangalore House Price Prediction

### AI Powered Real Estate Valuation System

Predict Bengaluru property prices using Machine Learning.

---
""")

# -------------------------
# SIDEBAR
# -------------------------

st.sidebar.header("🏡 Property Details")

# -------------------------
# INPUT SECTION
# -------------------------

col1, col2 = st.columns(2)

with col1:

    sqft = st.number_input(
        "📏 Total Square Feet",
        min_value=300,
        max_value=10000,
        value=1200
    )

    bath = st.number_input(
        "🚿 Bathrooms",
        min_value=1,
        max_value=10,
        value=2
    )

with col2:

    bhk = st.number_input(
        "🛏 BHK",
        min_value=1,
        max_value=10,
        value=2
    )

# -------------------------
# LOCATION
# -------------------------

location_columns = [
    col for col in data_columns
    if col not in [
        "total_sqft",
        "bath",
        "bhk",
        "price_per_sqft"
    ]
]

display_locations = {
    loc: loc.replace("location_", "").title()
    for loc in location_columns
}

selected_display = st.selectbox(
    "📍 Location",
    sorted(display_locations.values())
)

location = [
    k for k, v in display_locations.items()
    if v == selected_display
][0]

# -------------------------
# CREATE INPUT VECTOR
# -------------------------

x = np.zeros(len(data_columns))

if "total_sqft" in data_columns:
    x[data_columns.index("total_sqft")] = sqft

if "bath" in data_columns:
    x[data_columns.index("bath")] = bath

if "bhk" in data_columns:
    x[data_columns.index("bhk")] = bhk

if location in data_columns:
    loc_index = data_columns.index(location)
    x[loc_index] = 1

# -------------------------
# BUTTON
# -------------------------

predict_btn = st.button(
    "🔍 Predict House Price",
    use_container_width=True
)

# -------------------------
# PREDICTION
# -------------------------

if predict_btn:

    st.markdown("## 📋 Property Summary")

    st.info(f"""
📏 Area: {sqft} Sqft

🛏 BHK: {bhk}

🚿 Bathrooms: {bath}

📍 Location: {selected_display}
""")

    prediction = model.predict([x])[0]

    # Safety check
    if prediction < 0:
        prediction = abs(prediction)

    st.markdown("## 💰 Predicted Price")

    if prediction >= 100:

        st.metric(
            label="Estimated Property Value",
            value=f"₹ {prediction/100:.2f} Cr"
        )

    else:

        st.metric(
            label="Estimated Property Value",
            value=f"₹ {prediction:.2f} Lakhs"
        )

    st.success(
        f"Predicted Price: ₹ {prediction:.2f} Lakhs"
    )

    st.balloons()

# -------------------------
# MODEL PERFORMANCE
# -------------------------

st.markdown("---")

st.subheader("📊 Model Performance")

st.metric(
    "R² Score",
    "0.89"
)

# Replace 0.89 with your actual best model score

# -------------------------
# FOOTER
# -------------------------

st.markdown("""
---

### About This Project

This application predicts Bangalore house prices using Machine Learning.

### Features Used

- 📏 Total Square Feet
- 🛏 BHK
- 🚿 Bathrooms
- 📍 Location

### Built With

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit

### Developer

Pranay Kumar
""")