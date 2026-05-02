# notebooks/02_ingest.py
import pandas as pd

SCHEMA = {
    "LotArea": "float64",
    "OverallQual": "int64",
    "OverallCond": "int64",
    "YearBuilt": "int64",
    "YearRemodAdd": "int64",
    "TotalBsmtSF": "float64",
    "GrLivArea": "float64",
    "FullBath": "int64",
    "HalfBath": "int64",
    "TotRmsAbvGrd": "int64",
    "Fireplaces": "int64",
    "GarageCars": "float64",
    "GarageArea": "float64",
    "MSZoning": "category",
    "Neighborhood": "category",
    "BldgType": "category",
    "HouseStyle": "category",
    "Exterior1st": "category",
    "KitchenQual": "category",
    "ExterQual": "category",
    "Foundation": "category",
    "CentralAir": "category",
    "PavedDrive": "category",
    "HeatingQC": "category",
    "SalePrice": "float64"
}

df = pd.read_csv("data/houses.csv")
for k, v in SCHEMA.items():
    if k in df.columns:
        df[k] = df[k].astype(v)
df.to_parquet("data/houses.parquet")
print(df.shape, df.SalePrice.describe())