# Sales Prediction Dashboard

Regression-based sales forecasting with a live Streamlit dashboard.
Train Linear Regression, Decision Tree, and Random Forest models on historical sales data, then get predictions instantly — either one-at-a-time or via a batch CSV report you can download.

## Project structure
- `generate_data.py` — synthetic historical sales dataset (with missing values)
- `preprocess.py` — missing-value handling + categorical encoding + train/test split
- `train_models.py` — Linear Regression, Decision Tree, Random Forest
- `evaluate.py` — R2, MAE, RMSE metrics
- `visualize.py` — actual vs predicted, residuals, feature importance
- `app.py` — Streamlit dashboard (Single Prediction + Custom Report)
- `run_all.py` — runs the full training pipeline
- `data/sales_data.csv` — generated dataset
- `models/*.joblib` — preprocessor + trained models
- `visuals/*.png` — charts
- `README.md` — this file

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

## Dashboard features

### Single Prediction
Pick a model (Linear Regression / Decision Tree / Random Forest) and enter store details in the sidebar:
- Store ID, Product Category, Region, Promotion, Holiday
- Discount (%), Temperature (°C), Customer Count, Date

Get an instant predicted sales value plus the model's test R².

### Custom Report (Batch)
Upload a CSV with multiple rows to generate predictions for all of them at once, then download a full report.

**Required CSV columns:**
```
Store_ID, Product_Category, Region, Promotion, Holiday,
Discount, Temperature, Customer_Count, Date
```

Example row:
```
S001,Electronics,North,Yes,No,10.0,25.0,150,2024-01-15
```

The report shows:
- Summary metrics (rows predicted, total & average predicted sales)
- A preview table of all predictions
- Predicted sales by product category chart
- A download button to save `sales_prediction_report.csv`

## Model results (test set)
| Model | Test R² | Test MAE | Test RMSE |
|-------|---------|----------|-----------|
| Linear Regression | **0.8296** | 254.13 | 329.24 |
| Random Forest | 0.8030 | 274.32 | 353.97 |
| Decision Tree | 0.6059 | 391.30 | 500.67 |

## How it works
1. **Generate** 5,000 rows of sales history with injected missing values.
2. **Preprocess** — fill missing numerics with medians, categoricals with mode; one-hot encode categories; scale numerics; extract date features (year, month, day-of-week, weekend).
3. **Train** Linear Regression, Decision Tree, and Random Forest regressors.
4. **Evaluate** R2 / MAE / RMSE per model; plot actual vs predicted, residuals, and feature importance.
5. **Predict** live via the Streamlit dashboard, single or batch.

## Tech stack
pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit · joblib
