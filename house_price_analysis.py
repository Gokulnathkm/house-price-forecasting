# ==========================================
# HOUSE PRICE FORECASTING & MARKET ANALYSIS
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from scipy.stats import wilcoxon
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# LOAD DATA
# ==========================================

file_path = "House_Price_India.csv"
df = pd.read_csv(file_path)

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.dropna(subset=['Date'])

# ==========================================
# TIME SERIES ANALYSIS
# ==========================================

df_time_series = df.groupby('Date')['Price'].mean()

plt.figure(figsize=(12,6))
plt.plot(df_time_series)
plt.title("House Price Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Average Price")
plt.grid()
plt.show()

# Moving Average
plt.figure(figsize=(12,6))
plt.plot(df_time_series, label="Original")
plt.plot(df_time_series.rolling(30).mean(), label="30-Day Moving Avg")
plt.legend()
plt.title("Moving Average Trend")
plt.grid()
plt.show()

# ACF & PACF
fig, axes = plt.subplots(1,2, figsize=(14,5))
plot_acf(df_time_series.dropna(), ax=axes[0], lags=20)
plot_pacf(df_time_series.dropna(), ax=axes[1], lags=20)
plt.show()

# ==========================================
# ARIMA MODEL
# ==========================================

model = ARIMA(df_time_series.dropna(), order=(2,0,2))
model_fit = model.fit()

forecast_steps = 30
forecast = model_fit.forecast(steps=forecast_steps)

forecast_dates = pd.date_range(
    start=df_time_series.index[-1] + pd.Timedelta(days=1),
    periods=forecast_steps
)

plt.figure(figsize=(12,6))
plt.plot(df_time_series, label="Historical")
plt.plot(forecast_dates, forecast, linestyle='dashed', color='red', label="Forecast")
plt.legend()
plt.title("ARIMA Forecast")
plt.grid()
plt.show()

print("\nNext 30 Days Forecast:")
print(forecast)

# ==========================================
# RESIDUAL ANALYSIS
# ==========================================

residuals = model_fit.resid

plt.figure(figsize=(10,6))
plt.plot(residuals)
plt.title("Residuals")
plt.grid()
plt.show()

sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.show()

# ==========================================
# PCA & FACTOR ANALYSIS
# ==========================================

df_numeric = df.select_dtypes(include='number').dropna()

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_numeric)

pca = PCA()
pca_components = pca.fit_transform(scaled_data)

plt.figure(figsize=(8,6))
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.title("Cumulative Explained Variance")
plt.xlabel("Components")
plt.ylabel("Variance")
plt.grid()
plt.show()

# KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(pca_components[:, :2])

plt.figure(figsize=(8,6))
sns.scatterplot(x=pca_components[:,0], y=pca_components[:,1], hue=clusters)
plt.title("KMeans Clustering")
plt.show()

# ==========================================
# CLASSIFICATION (Bedrooms Example)
# ==========================================

if 'number of bedrooms' in df.columns:

    target = df['number of bedrooms']
    features = df.select_dtypes(include='number').drop('number of bedrooms', axis=1).dropna()

    X_scaled = StandardScaler().fit_transform(features)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, target, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# ==========================================
# STATISTICAL TEST (WILCOXON)
# ==========================================

df_sorted = df_time_series.dropna().sort_index()

midpoint = len(df_sorted)//2
prices_1 = df_sorted[:midpoint]
prices_2 = df_sorted[midpoint:midpoint+len(prices_1)]

if len(prices_1) == len(prices_2):
    stat, p_value = wilcoxon(prices_1, prices_2)
    print("\nWilcoxon Test Results:")
    print("Statistic:", stat)
    print("p-value:", p_value)
else:
    print("Wilcoxon test skipped (unequal lengths)")

rmse = np.sqrt(mean_squared_error(df_time_series[-30:], forecast))
print("RMSE:", rmse)