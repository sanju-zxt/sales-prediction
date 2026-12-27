"""Train Linear Regression, Decision Tree, and Random Forest regression models."""
import os
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

X_train, X_test, y_train, y_test = joblib.load("models/split.joblib")

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=15),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
}

os.makedirs("models", exist_ok=True)

trained = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    trained[name] = model
    joblib.dump(model, f"models/{name.lower().replace(' ', '_')}.joblib")

    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{name:20s} | R2={r2:.4f} | MAE={mae:,.2f} | RMSE={rmse:,.2f}")

joblib.dump(trained, "models/all_models.joblib")
print("\nAll models trained and saved to models/")
