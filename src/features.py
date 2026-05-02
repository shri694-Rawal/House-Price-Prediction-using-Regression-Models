# src/features.py
import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Age"] = 2023 - df["YearBuilt"]
    df["RemodAge"] = 2023 - df["YearRemodAdd"]
    df["BathsTotal"] = df["FullBath"] + 0.5 * df["HalfBath"]
    df["RoomsPerArea"] = df["TotRmsAbvGrd"] / (df["GrLivArea"].replace(0, 1))
    df["GarageQualCars"] = df["GarageCars"].fillna(0) * (df["GarageArea"].fillna(0) / 200)
    return df