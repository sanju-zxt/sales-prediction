"""Generate a synthetic historical sales dataset with missing values."""
import os
import numpy as np
import pandas as pd

np.random.seed(42)
n = 5000

date_range = pd.date_range(start="2023-01-01", end="2024-12-31", periods=n)

data = pd.DataFrame({
    "Date": date_range,
    "Store_ID": np.random.choice([f"S{i:03d}" for i in range(1, 21)], n),
    "Product_Category": np.random.choice(
        ["Electronics", "Clothing", "Groceries", "Furniture", "Toys"],
        n, p=[0.25, 0.25, 0.25, 0.15, 0.10]),
    "Region": np.random.choice(["North", "South", "East", "West"], n),
    "Promotion": np.random.choice(["Yes", "No"], n, p=[0.30, 0.70]),
    "Discount": np.random.uniform(0, 30, n).round(2),
    "Holiday": np.random.choice(["Yes", "No"], n, p=[0.10, 0.90]),
    "Temperature": np.random.normal(25, 7, n).round(1),
    "Customer_Count": np.random.poisson(150, n),
})

# Sales = underlying drivers + noise
base = (
    data["Customer_Count"] * 12
    + data["Discount"] * 40
    + np.where(data["Promotion"] == "Yes", 800, 0)
    + np.where(data["Holiday"] == "Yes", 1500, 0)
    + (data["Temperature"] - 20) * 30
    + np.where(data["Product_Category"] == "Electronics", 600, 0)
    + np.where(data["Product_Category"] == "Furniture", 400, 0)
    + np.where(data["Region"] == "North", 200, 0)
)
noise = np.random.normal(0, 300, n)
data["Sales"] = (base + noise).round(2)

# Inject missing values so preprocessing has real work to do
for col in ["Discount", "Temperature", "Customer_Count"]:
    mask = np.random.rand(n) < 0.05
    data.loc[mask, col] = np.nan
for col in ["Product_Category", "Region", "Promotion", "Holiday"]:
    mask = np.random.rand(n) < 0.03
    data.loc[mask, col] = np.nan

os.makedirs("data", exist_ok=True)
data.to_csv("data/sales_data.csv", index=False)
print(f"Generated {len(data)} rows -> data/sales_data.csv")
print(data.head())
print("\nMissing values per column:\n", data.isnull().sum())
