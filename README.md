# Sales Prediction Dashboard

Regression-based sales forecasting with a live Streamlit dashboard.

## Project structure
- `generate_data.py` — synthetic historical sales dataset (with missing values)
- `preprocess.py` — missing-value handling + categorical encoding + train/test split
- `train_models.py` — Linear Regression, Decision Tree, Random Forest
- `evaluate.py` — R2, MAE, RMSE metrics
- `visualize.py` — actual vs predicted, residuals, feature importance
- `app.py` — Streamlit dashboard for live predictions
- `run_all.py` — runs the full training pipeline
- `data/sales_data.csv` — generated dataset
- `models/*.joblib` — preprocessor + trained models
- `visuals/*.png` — charts

## Quick start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build data, preprocess, train, evaluate, visualize
python run_all.py

# 3. Launch the live dashboard
streamlit run app.py
# Then open: http://localhost:8501
```

## What it does
1. Generates 5,000 rows of sales history (date, store, category, region, promo, holiday, discount, temperature, customers).
2. Fills missing numeric values with medians, categorical with mode.
3. One-hot encodes categories, scales numerics, extracts date features.
4. Trains Linear Regression, Decision Tree, Random Forest.
5. Reports R2 / MAE / RMSE per model and plots actual vs predicted.
6. Dashboard lets you pick a model and enter live inputs for an instant sales forecast.
