# House Price Prediction using Regression Models

## Project Overview
This project builds a complete regression system to predict house sale prices based on property and location features. It includes data preprocessing, model training with multiple algorithms, evaluation, a FastAPI inference API, and a Next.js mini-dashboard for visualization.

## Problem Statement
House price prediction helps real estate companies, banks, investors, buyers, and sellers make informed decisions. It solves the problem of estimating fair market values quickly and accurately, reducing time-on-market and mispricing risks.

## Industry Relevance
- **Real Estate Portals**: Provide instant price estimates for listings.
- **Banks**: Use for mortgage underwriting and collateral valuation.
- **Investors**: Assess property values for investment decisions.
- **Buyers/Sellers/Brokers**: Get fair price insights.

## Tech Stack
- **Python**: Core language
- **Pandas, NumPy**: Data manipulation
- **Scikit-learn**: Machine learning
- **XGBoost**: Advanced regression model
- **Optuna**: Hyperparameter tuning
- **SHAP**: Model explainability
- **FastAPI**: Inference API
- **Next.js**: Dashboard
- **Docker**: Containerization

## Dataset
Synthetic housing data with features like area, bedrooms, location, age, etc. (1000 records)

## Model Used
- Linear Regression, Ridge, Lasso, Random Forest, XGBoost
- Best: XGBoost with tuned hyperparameters

## Results
- RMSE: 23468
- MAE: 19102
- R²: 0.73

## How to Run

### Prerequisites
- Python 3.8+
- Node.js 16+ (for dashboard)

### Installation
1. Clone the repo
2. Install Python dependencies: `pip install -r requirements.txt`
3. For dashboard: `cd web && npm install`

### Run Pipeline
```bash
python main.py
```

### Start API
```bash
uvicorn serving.app:app --reload
```

### Start Dashboard
```bash
cd web && npm run dev
```

## Screenshots
- Dataset preview
- EDA charts (distribution, scatter, heatmap)
- Model evaluation metrics
- SHAP summary plot
- Dashboard UI

## Learning Outcomes
- Data preprocessing and feature engineering
- Regression model training and evaluation
- Hyperparameter tuning
- API development
- Dashboard creation
- GitHub project management

## Author
[Your Name]

## License
MIT