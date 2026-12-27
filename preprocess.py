"""Preprocess sales data: handle missing values, encode categories, split train/test."""
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/sales_data.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Feature engineering from date
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

feature_cols = [
    "Store_ID", "Product_Category", "Region", "Promotion", "Holiday",
    "Discount", "Temperature", "Customer_Count", "Year", "Month",
    "DayOfWeek", "IsWeekend",
]
target = "Sales"

X = df[feature_cols]
y = df[target]

numeric_features = ["Discount", "Temperature", "Customer_Count", "Year", "Month",
                    "DayOfWeek", "IsWeekend"]
categorical_features = ["Store_ID", "Product_Category", "Region", "Promotion", "Holiday"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Recover readable feature names after one-hot encoding
cat_feature_names = preprocessor.named_transformers_["cat"]["onehot"] \
    .get_feature_names_out(categorical_features)
all_feature_names = numeric_features + list(cat_feature_names)

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Save preprocessor + feature names so the dashboard can reuse them for live input
joblib.dump(preprocessor, "models/preprocessor.joblib")
joblib.dump(all_feature_names, "models/feature_names.joblib")

pd.DataFrame(X_train_processed, columns=all_feature_names) \
    .assign(Sales=y_train.values).to_csv("data/train_processed.csv", index=False)
pd.DataFrame(X_test_processed, columns=all_feature_names) \
    .assign(Sales=y_test.values).to_csv("data/test_processed.csv", index=False)

joblib.dump((X_train_processed, X_test_processed, y_train, y_test), "models/split.joblib")

print("Preprocessing complete.")
print(f"Train: {X_train_processed.shape} | Test: {X_test_processed.shape}")
print(f"Total features after encoding: {len(all_feature_names)}")
