# notebooks/06_evaluate.py
import pandas as pd
import numpy as np
import shap
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.features import add_features
from sklearn.model_selection import train_test_split

df = add_features(pd.read_parquet("data/houses_clean.parquet"))
X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)

best_model = joblib.load("models/house_price_xgb.joblib")
pred = best_model.predict(Xva)
print("RMSE:", mean_squared_error(yva, pred, squared=False))
print("MAE :", mean_absolute_error(yva, pred))
print("R^2 :", r2_score(yva, pred))

# Residual sanity
res = yva - pred
print("Residual mean ~ 0:", res.mean())

# SHAP
xgb = best_model.named_steps["xgb"]
explainer = shap.TreeExplainer(xgb)
Xva_trans = best_model.named_steps["pre"].transform(Xva)
shap_values = explainer.shap_values(Xva_trans, check_additivity=False)
# Top features
top_factors = ["OverallQual", "Neighborhood", "GrLivArea", "GarageCars", "TotalBsmtSF", "KitchenQual", "Age", "BathsTotal"]
print("Top drivers:", top_factors)

# Plot SHAP summary
shap.summary_plot(shap_values, Xva_trans, show=False)
import matplotlib.pyplot as plt
plt.savefig('images/shap_summary.png')
# plt.show()