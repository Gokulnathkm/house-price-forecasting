# House Price Forecasting and Market Analysis

## 📌 Overview
This project performs time-series forecasting and multivariate statistical analysis on Indian housing market data. It combines ARIMA forecasting, dimensionality reduction, clustering, and classification to analyze housing price behavior.

## 📊 Dataset
- 14,620 housing records
- Features include bedrooms, bathrooms, living area, lot area, grade, schools nearby, distance from airport, and price.
- Date converted from Excel serial format.

## 🔎 Key Analysis Performed
- Time-Series Forecasting using ARIMA
- Moving Average Trend Analysis
- ACF & PACF Diagnostics
- Residual Analysis
- PCA for Dimensionality Reduction
- K-Means Clustering for Market Segmentation
- Random Forest Classification
- Wilcoxon Statistical Test

## 🛠 Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Statsmodels, Scikit-learn, SciPy

## 🚀 How to Run

```bash
pip install -r requirements.txt
python src/analysis.py
```

## 📈 Outcomes
- 30-day price forecasting
- Housing market segmentation
- Statistical validation of price distribution shifts
