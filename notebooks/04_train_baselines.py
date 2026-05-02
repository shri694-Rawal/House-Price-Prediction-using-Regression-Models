# notebooks/04_train_baselines.py
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from src.features import add_features
from src.pipeline import pre
from sklearn.metrics import make_scorer, mean_squared_error

df = pd.read_parquet("data/houses_clean.parquet")
df = add_features(df)
X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)
rmse_scorer = make_scorer(rmse, greater_is_better=False)

models = {
    "Linear": Pipeline([("pre", pre), ("m", LinearRegression())]),
    "Ridge": Pipeline([("pre", pre), ("m", Ridge(alpha=5.0))]),
    "Lasso": Pipeline([("pre", pre), ("m", Lasso(alpha=0.0005, max_iter=5000))]),
    "RF": Pipeline([("pre", pre), ("m", RandomForestRegressor(n_estimators=400, random_state=42))])
}
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for name, pipe in models.items():
    scores = -cross_val_score(pipe, X, y, cv=kf, scoring=rmse_scorer)
    print(name, "RMSE:", scores.mean(), "±", scores.std())