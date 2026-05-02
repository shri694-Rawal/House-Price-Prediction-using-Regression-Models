# notebooks/03_eda.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_parquet("data/houses.parquet")
df["log_price"] = np.log1p(df["SalePrice"])
print(df[["SalePrice", "log_price"]].describe())

# Simple outlier rule
mask = (df["GrLivArea"] < df["GrLivArea"].quantile(0.99)) & (df["LotArea"] < df["LotArea"].quantile(0.99))
df = df[mask].reset_index(drop=True)
df.to_parquet("data/houses_clean.parquet")

# EDA plots
plt.figure(figsize=(10, 6))
sns.histplot(df['SalePrice'], kde=True)
plt.title('Distribution of SalePrice')
plt.savefig('images/sale_price_dist.png')
# plt.show()

plt.figure(figsize=(10, 6))
sns.scatterplot(x='GrLivArea', y='SalePrice', data=df)
plt.title('GrLivArea vs SalePrice')
plt.savefig('images/grliv_area_vs_price.png')
# plt.show()

# Correlation heatmap
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('images/correlation_heatmap.png')
# plt.show()