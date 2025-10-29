# House Price Regression (Synthetic)
# ----------------------------------
# Features: sqft (area), bhk (bedrooms), age (years)
# Target:   price (INR)
#
# What it does:
# 1) Generates a synthetic dataset and saves to data/housing.csv
# 2) Splits train/test
# 3) Trains LinearRegression
# 4) Computes MAE, MSE, RMSE, R^2 and saves to results/metrics.txt
# 5) Saves learned coefficients to results/coefficients.csv
# 6) Saves model pickle to model/house_lr.pkl
# 7) Generates two plots to results/:
#       - parity_plot.png  (y_true vs y_pred)
#       - residuals_plot.png (residuals vs predictions)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# --- Utilities ----------------------------------------------------------------
def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("model", exist_ok=True)

def save_metrics(mae, mse, rmse, r2, path="results/metrics.txt"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"MAE={mae:.4f}\n")
        f.write(f"MSE={mse:.4f}\n")
        f.write(f"RMSE={rmse:.4f}\n")
        f.write(f"R2={r2:.6f}\n")

def parity_plot(y_true, y_pred, path="results/parity_plot.png"):
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.7)
    # 45-degree reference line
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title("Parity Plot: True vs Predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def residuals_plot(y_pred, residuals, path="results/residuals_plot.png"):
    plt.figure()
    plt.scatter(y_pred, residuals, alpha=0.7)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (y_true - y_pred)")
    plt.title("Residuals vs Predictions")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# --- Main workflow -------------------------------------------------------------
def main():
    ensure_dirs()

    # 1) Create synthetic dataset
    rng = np.random.default_rng(42)
    n = 300
    sqft = rng.normal(1200, 350, n).clip(400, 2800)
    bhk = rng.integers(1, 6, n)                 # 1..5 bedrooms
    age = rng.integers(0, 35, n)                # 0..34 years

    # True underlying relationship (you can tweak constants to simulate your market)
    # base price ~ 2,300 INR per sqft + 3.2 lakh per bedroom - 17,000 per year of age
    noise = rng.normal(0, 1.3e5, n)             # noise ~ ±1.3 lakh
    price = 2300 * sqft + 3.2e5 * bhk - 1.7e4 * age + noise

    df = pd.DataFrame({"sqft": sqft, "bhk": bhk, "age": age, "price": price})
    df.to_csv("data/housing.csv", index=False)

    # 2) Train/test split
    X = df[["sqft", "bhk", "age"]].values
    y = df["price"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3) Model
    model = LinearRegression().fit(Xtr, ytr)

    # 4) Evaluation
    ypred = model.predict(Xte)
    mae = mean_absolute_error(yte, ypred)
    mse = mean_squared_error(yte, ypred)
    rmse = np.sqrt(mse)
    r2 = r2_score(yte, ypred)

    print(f"MAE  : {mae:,.2f}")
    print(f"MSE  : {mse:,.2f}")
    print(f"RMSE : {rmse:,.2f}")
    print(f"R^2  : {r2:.4f}")

    save_metrics(mae, mse, rmse, r2)

    # 5) Coefficients / Interpretability
    coef_df = pd.DataFrame({
        "feature": ["sqft", "bhk", "age"],
        "coefficient": model.coef_
    })
    coef_df.to_csv("results/coefficients.csv", index=False)

    # 6) Save model
    with open("model/house_lr.pkl", "wb") as f:
        pickle.dump(model, f)

    # 7) Plots
    residuals = yte - ypred
    parity_plot(yte, ypred)
    residuals_plot(ypred, residuals)

    # Print where outputs went
    print("Saved:")
    print(" - data/housing.csv")
    print(" - results/metrics.txt")
    print(" - results/coefficients.csv")
    print(" - results/parity_plot.png")
    print(" - results/residuals_plot.png")
    print(" - model/house_lr.pkl")

if __name__ == "__main__":
    main()
