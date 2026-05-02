# serving/app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("../models/house_price_xgb.joblib")

class House(BaseModel):
    LotArea: float
    OverallQual: int
    OverallCond: int
    YearBuilt: int
    YearRemodAdd: int
    TotalBsmtSF: float
    GrLivArea: float
    FullBath: int
    HalfBath: int
    TotRmsAbvGrd: int
    Fireplaces: int
    GarageCars: float
    GarageArea: float
    MSZoning: str
    Neighborhood: str
    BldgType: str
    HouseStyle: str
    Exterior1st: str
    KitchenQual: str
    ExterQual: str
    Foundation: str
    CentralAir: str
    PavedDrive: str
    HeatingQC: str

@app.post("/predict")
def predict(h: House):
    x = [h.model_dump()]
    y = float(model.predict(x)[0])
    return {"pred_price": y}

@app.post("/explain")
def explain(h: House):
    # lightweight placeholder; plug SHAP for full detail
    return {"top_factors_hint": ["OverallQual", "Neighborhood", "GrLivArea", "GarageCars", "TotalBsmtSF"]}