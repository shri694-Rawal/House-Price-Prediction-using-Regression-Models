// web/app/page.tsx
'use client'
import { useState } from 'react';

export default function Home(){
  const [price, setPrice] = useState<number | null>(null);
  async function estimate(){
    const payload = {
      LotArea: 5400, OverallQual: 7, OverallCond: 5, YearBuilt: 2008, YearRemodAdd: 2015,
      TotalBsmtSF: 900, GrLivArea: 1800, FullBath: 2, HalfBath: 1, TotRmsAbvGrd: 7,
      Fireplaces: 1, GarageCars: 2, GarageArea: 420, MSZoning: "RL", Neighborhood: "NAmes",
      BldgType: "1Fam", HouseStyle: "2Story", Exterior1st: "VinylSd", KitchenQual: "TA",
      ExterQual: "TA", Foundation: "PConc", CentralAir: "Y", PavedDrive: "Y", HeatingQC: "Ex"
    };
    const r = await fetch('http://localhost:8000/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const j = await r.json();
    setPrice(j.pred_price);
  }
  return (
    <div className="max-w-xl mx-auto p-6">
      <h1 className="text-2xl font-bold">House Price Estimator</h1>
      <button onClick={estimate} className="mt-4 px-4 py-2 bg-blue-600 text-white rounded">Estimate</button>
      {price && <div className="mt-4 p-4 border rounded">Predicted Price: <b>${price.toLocaleString()}</b></div>}
      <p className="text-xs opacity-70 mt-3">Tip: Quality, neighborhood, and living area usually drive most of the value.</p>
    </div>
  );
}