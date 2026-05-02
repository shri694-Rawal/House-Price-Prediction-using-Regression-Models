# notebooks/01_data_generation.py
import pandas as pd
import numpy as np

# Generate synthetic house data
np.random.seed(42)
n = 1000

# Features
data = {
    'LotArea': np.random.normal(8000, 2000, n).clip(1000, 20000),
    'OverallQual': np.random.randint(1, 11, n),
    'OverallCond': np.random.randint(1, 11, n),
    'YearBuilt': np.random.randint(1900, 2023, n),
    'YearRemodAdd': np.random.randint(1950, 2023, n),
    'TotalBsmtSF': np.random.normal(1000, 300, n).clip(0, 3000),
    'GrLivArea': np.random.normal(1500, 500, n).clip(300, 4000),
    'FullBath': np.random.randint(0, 5, n),
    'HalfBath': np.random.randint(0, 3, n),
    'TotRmsAbvGrd': np.random.randint(2, 15, n),
    'Fireplaces': np.random.randint(0, 4, n),
    'GarageCars': np.random.randint(0, 4, n),
    'GarageArea': np.random.normal(500, 200, n).clip(0, 1500),
    'MSZoning': np.random.choice(['RL', 'RM', 'FV', 'RH', 'C'], n),
    'Neighborhood': np.random.choice(['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst'], n),
    'BldgType': np.random.choice(['1Fam', '2fmCon', 'Duplex', 'TwnhsE', 'Twnhs'], n),
    'HouseStyle': np.random.choice(['1Story', '2Story', '1.5Fin', 'SLvl', 'SFoyer'], n),
    'Exterior1st': np.random.choice(['VinylSd', 'HdBoard', 'MetalSd', 'Wd Sdng', 'Plywood'], n),
    'KitchenQual': np.random.choice(['TA', 'Gd', 'Ex', 'Fa'], n),
    'ExterQual': np.random.choice(['TA', 'Gd', 'Ex', 'Fa'], n),
    'Foundation': np.random.choice(['PConc', 'CBlock', 'BrkTil', 'Wood', 'Slab'], n),
    'CentralAir': np.random.choice(['Y', 'N'], n),
    'PavedDrive': np.random.choice(['Y', 'P', 'N'], n),
    'HeatingQC': np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], n),
}

df = pd.DataFrame(data)

# Generate SalePrice based on features (simplified model)
# Base price + contributions
base_price = 50000
price = (base_price +
         df['LotArea'] * 5 +
         df['OverallQual'] * 10000 +
         df['GrLivArea'] * 50 +
         df['FullBath'] * 5000 +
         df['GarageCars'] * 10000 +
         (2023 - df['YearBuilt']) * -100 +  # older houses cheaper? Wait, usually newer more expensive
         np.random.normal(0, 20000, n))  # noise

# Adjust for categorical
price += np.where(df['Neighborhood'] == 'Somerst', 20000, 0)
price += np.where(df['KitchenQual'] == 'Ex', 15000, 0)
price = np.maximum(price, 30000)  # min price

df['SalePrice'] = price.astype(int)

# Save to data/houses.csv
df.to_csv('data/houses.csv', index=False)
print(f"Generated {n} synthetic house records.")
print(df.head())