"""Streamlit dashboard: live sales prediction + model performance."""
import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="Sales Prediction Dashboard",
                   page_icon="📈", layout="wide")

MODEL_DIR = "models"
VISUALS_DIR = "visuals"


@st.cache_resource
def load_assets():
    preprocessor = joblib.load(f"{MODEL_DIR}/preprocessor.joblib")
    feature_names = joblib.load(f"{MODEL_DIR}/feature_names.joblib")
    models = {
        "Linear Regression": joblib.load(f"{MODEL_DIR}/linear_regression.joblib"),
        "Decision Tree": joblib.load(f"{MODEL_DIR}/decision_tree.joblib"),
        "Random Forest": joblib.load(f"{MODEL_DIR}/random_forest.joblib"),
    }
    results = pd.read_csv("data/evaluation_results.csv")
    return preprocessor, feature_names, models, results


preprocessor, feature_names, models, results = load_assets()

st.title("📈 Sales Prediction Dashboard")
st.markdown(
    "Forecast future sales from historical data. "
    "Pick a model, enter the store details, and get a live prediction."
)

# ---------------- Sidebar inputs ----------------
st.sidebar.header("🔧 Input Features")

store_id = st.sidebar.selectbox("Store ID",
                                [f"S{i:03d}" for i in range(1, 21)], index=0)
product_category = st.sidebar.selectbox(
    "Product Category", ["Electronics", "Clothing", "Groceries", "Furniture", "Toys"])
region = st.sidebar.selectbox("Region", ["North", "South", "East", "West"])
promotion = st.sidebar.selectbox("Promotion", ["Yes", "No"])
holiday = st.sidebar.selectbox("Holiday", ["Yes", "No"])
discount = st.sidebar.slider("Discount (%)", 0.0, 50.0, 10.0)
temperature = st.sidebar.slider("Temperature (°C)", -10, 45, 25)
customer_count = st.sidebar.number_input("Customer Count", 0, 5000, 150)
date = st.sidebar.date_input("Date")

model_choice = st.sidebar.selectbox("Model", list(models.keys()), index=2)

# Build raw input frame matching training columns
year = date.year
month = date.month
dayofweek = pd.Timestamp(date).dayofweek
is_weekend = 1 if dayofweek >= 5 else 0

input_df = pd.DataFrame([{
    "Store_ID": store_id,
    "Product_Category": product_category,
    "Region": region,
    "Promotion": promotion,
    "Holiday": holiday,
    "Discount": discount,
    "Temperature": float(temperature),
    "Customer_Count": int(customer_count),
    "Year": year,
    "Month": month,
    "DayOfWeek": int(dayofweek),
    "IsWeekend": is_weekend,
}])

# ---------------- Prediction ----------------
model = models[model_choice]
X_input = preprocessor.transform(input_df)
prediction = float(model.predict(X_input)[0])

# ---------------- Main layout ----------------
c1, c2, c3 = st.columns(3)
c1.metric("🏷 Selected Model", model_choice)
c2.metric("🔮 Predicted Sales", f"${prediction:,.2f}")
test_r2 = results.loc[results["Model"] == model_choice, "Test R2"].values[0]
c3.metric("📊 Test R²", f"{test_r2:.4f}")

st.divider()

st.subheader("📋 Model Performance Comparison")
st.dataframe(results.round(4), use_container_width=True, hide_index=True)

st.divider()

st.subheader("📈 Diagnostics & Visuals")
col_a, col_b = st.columns(2)
with col_a:
    if os.path.exists(f"{VISUALS_DIR}/model_comparison.png"):
        st.image(f"{VISUALS_DIR}/model_comparison.png",
                 caption="Actual vs Predicted + Model Comparison")
with col_b:
    if os.path.exists(f"{VISUALS_DIR}/residuals.png"):
        st.image(f"{VISUALS_DIR}/residuals.png",
                 caption="Residual Plot (Random Forest)")

if os.path.exists(f"{VISUALS_DIR}/feature_importance.png"):
    st.image(f"{VISUALS_DIR}/feature_importance.png",
             caption="Top Feature Importances (Random Forest)")

st.divider()
st.caption("Built with pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit")
