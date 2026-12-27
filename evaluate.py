"""Evaluate trained models: R2, MAE, RMSE on train & test sets."""
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

X_train, X_test, y_train, y_test = joblib.load("models/split.joblib")

results = []
for name in ["linear_regression", "decision_tree", "random_forest"]:
    model = joblib.load(f"models/{name}.joblib")
    preds_train = model.predict(X_train)
    preds_test = model.predict(X_test)
    results.append({
        "Model": name.replace("_", " ").title(),
        "Train R2": round(r2_score(y_train, preds_train), 4),
        "Test R2": round(r2_score(y_test, preds_test), 4),
        "Test MAE": round(mean_absolute_error(y_test, preds_test), 2),
        "Test RMSE": round(np.sqrt(mean_squared_error(y_test, preds_test)), 2),
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv("data/evaluation_results.csv", index=False)
print("\nSaved data/evaluation_results.csv")
