# notebooks/05_tune_optuna.py
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from src.features import add_features
from src.pipeline import pre

df = add_features(pd.read_parquet("data/houses_clean.parquet"))
X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)

def objective(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 400, 1200),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.0, 10.0),
        reg_alpha=trial.suggest_float("reg_alpha", 0.0, 2.0),
        random_state=42, n_jobs=-1, tree_method="hist"
    )
    pipe = Pipeline([("pre", pre), ("xgb", XGBRegressor(**params))])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xva)
    return mean_squared_error(yva, pred, squared=False)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=40)
best = study.best_params
print("Best params:", best)

best_model = Pipeline([("pre", pre), ("xgb", XGBRegressor(**best))])
best_model.fit(Xtr, ytr)

# Save model
import joblib
joblib.dump(best_model, "models/house_price_xgb.joblib")
print("Model saved.")