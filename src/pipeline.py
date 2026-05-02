# src/pipeline.py
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

NUM = ["LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd", "TotalBsmtSF",
       "GrLivArea", "FullBath", "HalfBath", "TotRmsAbvGrd",
       "Fireplaces", "GarageCars", "GarageArea", "Age", "RemodAge", "BathsTotal",
       "RoomsPerArea", "GarageQualCars"]
CAT = ["MSZoning", "Neighborhood", "BldgType", "HouseStyle", "Exterior1st",
       "KitchenQual", "ExterQual", "Foundation", "CentralAir", "PavedDrive", "HeatingQC"]

num = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("pt", PowerTransformer(method="yeo-johnson")),  # stabilize skew
    ("sc", StandardScaler())
])
cat = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

pre = ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])