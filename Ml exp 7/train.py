"""
train.py - Train a Linear Regression model on Salary_Data.csv and save it as model.pkl
Run this script first to generate the model before starting the Flask app.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os

# ── 1. Load data ──────────────────────────────────────────────────────────────
# If you have Salary_Data.csv, place it in the same directory.
# Otherwise, this script generates synthetic data automatically.

csv_path = "Salary_Data.csv"

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded '{csv_path}' with {len(df)} rows.")
else:
    print("[INFO] 'Salary_Data.csv' not found. Generating synthetic data...")
    np.random.seed(42)
    years = np.round(np.random.uniform(0.5, 20, 100), 1)
    salary = 30000 + years * 5500 + np.random.normal(0, 4000, 100)
    df = pd.DataFrame({"YearsExperience": years, "Salary": salary})
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Synthetic data saved to '{csv_path}'.")

# ── 2. Prepare features ───────────────────────────────────────────────────────
X = df[["YearsExperience"]].values
y = df["Salary"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── 3. Train model ────────────────────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
mse  = mean_squared_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n── Model Parameters ──────────────────────────────")
print(f"  Intercept (b0) : {model.intercept_:.2f}")
print(f"  Coefficient (b1): {model.coef_[0]:.2f}")
print(f"  MSE            : {mse:.2f}")
print(f"  R² Score       : {r2:.4f}")
print("──────────────────────────────────────────────────\n")

# ── 5. Save model ─────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "model.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

print(f"[INFO] Model saved to '{model_path}'.")
print("[INFO] You can now run 'python app.py' to start the Flask server.")