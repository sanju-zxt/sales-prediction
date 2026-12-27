"""Streamlit dashboard: live sales prediction + custom report."""
import os
import io
import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="Sales Prediction Dashboard",
                   page_icon="📈", layout="wide")

MODEL_DIR = "models"
VISUALS_DIR = "visuals"

REQUIRED_COLS = ["Store_ID", "Product_Category", "Region", "Promotion",
                 "Holiday", "Discount", "Temperature", "Customer_Count", "Date"]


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
    "Choose **Single Prediction** for one forecast, or **Custom Report** "
    "to upload a CSV and get batch predictions with a downloadable report."
)

# ---------------- Sidebar mode & model ----------------
st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio("Prediction Mode",
                        ["Single Prediction", "Custom Report"],
                        index=0)

model_choice = st.sidebar.selectbox("Model", list(models.keys()), index=2)
model = models[model_choice]

# ---------------- Single Prediction ----------------
if mode == "Single Prediction":
    st.sidebar.subheader("🔧 Input Features")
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

    X_input = preprocessor.transform(input_df)
    prediction = float(model.predict(X_input)[0])

    c1, c2, c3 = st.columns(3)
    c1.metric("🏷 Selected Model", model_choice)
    c2.metric("🔮 Predicted Sales", f"${prediction:,.2f}")
    test_r2 = results.loc[results["Model"] == model_choice, "Test R2"].values[0]
    c3.metric("📊 Test R²", f"{test_r2:.4f}")

    st.divider()

# ---------------- Custom Report (Batch) ----------------
else:
    st.sidebar.subheader("📁 Upload Report")
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    st.sidebar.caption("Required columns: " + ", ".join(REQUIRED_COLS))
    st.sidebar.caption("Date column should be YYYY-MM-DD")

    st.subheader("📄 Custom Report — Batch Sales Prediction")

    if uploaded is None:
        st.info("Upload a CSV file to generate a custom report.")
        st.markdown("**Example CSV structure:**")
        example = pd.DataFrame([{
            "Store_ID": "S001", "Product_Category": "Electronics",
            "Region": "North", "Promotion": "Yes", "Holiday": "No",
            "Discount": 10.0, "Temperature": 25.0, "Customer_Count": 150,
            "Date": "2024-01-15",
        }])
        st.dataframe(example, use_container_width=True, hide_index=True)
        st.stop()

    # Read and validate upload
    report_df = pd.read_csv(uploaded)
    missing = [c for c in REQUIRED_COLS if c not in report_df.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        st.stop()

    # Build features from uploaded data
    report_df["Date"] = pd.to_datetime(report_df["Date"], errors="coerce")
    report_df = report_df.dropna(subset=["Date"])

    report_df["Year"] = report_df["Date"].dt.year
    report_df["Month"] = report_df["Date"].dt.month
    report_df["DayOfWeek"] = report_df["Date"].dt.dayofweek
    report_df["IsWeekend"] = (report_df["DayOfWeek"] >= 5).astype(int)

    feature_df = report_df[REQUIRED_COLS + ["Year", "Month", "DayOfWeek", "IsWeekend"]].copy()

    # Predict
    X_report = preprocessor.transform(feature_df)
    preds = model.predict(X_report)
    report_df["Predicted_Sales"] = np.round(preds, 2)

    # Summary metrics
    total_rows = len(report_df)
    total_pred_sales = report_df["Predicted_Sales"].sum()
    avg_pred_sales = report_df["Predicted_Sales"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏷 Model", model_choice)
    c2.metric("📦 Rows Predicted", total_rows)
    c3.metric("💰 Total Predicted Sales", f"${total_pred_sales:,.2f}")
    c4.metric("📊 Avg Predicted Sale", f"${avg_pred_sales:,.2f}")

    st.divider()

    # Preview table
    st.subheader("🔍 Report Preview")
    st.dataframe(report_df.round(2), use_container_width=True, hide_index=True)

    # Download button
    csv_buffer = io.StringIO()
    report_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️ Download Custom Report (CSV)",
        data=csv_buffer.getvalue(),
        file_name="sales_prediction_report.csv",
        mime="text/csv",
    )

    st.divider()

    # Bar chart of predictions by category
    st.subheader("📊 Predicted Sales by Product Category")
    cat_sales = report_df.groupby("Product_Category")["Predicted_Sales"].sum().sort_values(ascending=False)
    st.bar_chart(cat_sales)

# ---------------- Shared: performance & visuals ----------------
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
