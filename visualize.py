"""Visualize actual vs predicted, residuals, feature importance, model comparison."""
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

X_train, X_test, y_train, y_test = joblib.load("models/split.joblib")

os.makedirs("visuals", exist_ok=True)

model_names = ["linear_regression", "decision_tree", "random_forest"]
titles = ["Linear Regression", "Decision Tree", "Random Forest"]
colors = ["steelblue", "orange", "green"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Actual vs Predicted for each model
for ax, name, title, color in zip(axes.flat[:3], model_names, titles, colors):
    model = joblib.load(f"models/{name}.joblib")
    preds = model.predict(X_test)
    ax.scatter(y_test, preds, alpha=0.5, color=color, edgecolor="k", linewidth=0.3)
    lo, hi = y_test.min(), y_test.max()
    ax.plot([lo, hi], [lo, hi], "r--", lw=2, label="Perfect fit")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title(f"{title}: Actual vs Predicted")
    ax.legend()
    ax.grid(True, alpha=0.3)

# Model comparison bar chart
ax = axes.flat[3]
results = pd.read_csv("data/evaluation_results.csv")
x = np.arange(len(results))
width = 0.35
ax.bar(x - width / 2, results["Test R2"], width, label="Test R²", color="seagreen")
rmse_norm = results["Test RMSE"] / results["Test RMSE"].max()
ax.bar(x + width / 2, rmse_norm, width, label="RMSE (normalized)", color="coral")
ax.set_xticks(x)
ax.set_xticklabels(results["Model"], rotation=15)
ax.set_ylabel("Score")
ax.set_title("Model Comparison")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("visuals/model_comparison.png", dpi=150)
plt.close()

# Residual plot for Random Forest
model = joblib.load("models/random_forest.joblib")
preds = model.predict(X_test)
residuals = y_test - preds

plt.figure(figsize=(8, 5))
sns.scatterplot(x=preds, y=residuals, alpha=0.6, color="teal")
plt.axhline(0, color="red", ls="--")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot (Random Forest)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("visuals/residuals.png", dpi=150)
plt.close()

# Feature importances
importances = model.feature_importances_
feature_names = joblib.load("models/feature_names.joblib")
fi = pd.DataFrame({"Feature": feature_names, "Importance": importances}) \
    .sort_values("Importance", ascending=False).head(12)

plt.figure(figsize=(9, 6))
sns.barplot(x="Importance", y="Feature", data=fi, palette="viridis")
plt.title("Top Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("visuals/feature_importance.png", dpi=150)
plt.close()

print("Visuals saved to visuals/")
