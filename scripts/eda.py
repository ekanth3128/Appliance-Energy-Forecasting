import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# -----------------------------
# Load data
# -----------------------------

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"

print("Downloading dataset...")

df = pd.read_csv(url)

df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")

# Hourly data
df = df.resample("h").mean()

# Fill missing values
df = df.interpolate(method="time")

os.makedirs("outputs/figures", exist_ok=True)

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Time Series Plot
# -----------------------------

plt.figure(figsize=(15,5))
plt.plot(df["Appliances"])
plt.title("Hourly Appliance Energy Consumption")
plt.xlabel("Date")
plt.ylabel("Energy Use")
plt.tight_layout()
plt.savefig("outputs/figures/time_series.png")
plt.close()

# -----------------------------
# Daily Pattern
# -----------------------------

daily = df.groupby(df.index.hour)["Appliances"].mean()

plt.figure(figsize=(10,5))
plt.plot(daily)
plt.title("Average Energy Usage by Hour of Day")
plt.xlabel("Hour")
plt.ylabel("Average Appliance Usage")
plt.tight_layout()
plt.savefig("outputs/figures/daily_pattern.png")
plt.close()

# -----------------------------
# Weekly Pattern
# -----------------------------

weekly = df.groupby(df.index.dayofweek)["Appliances"].mean()

plt.figure(figsize=(8,5))
plt.bar(
    ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],
    weekly
)

plt.title("Average Energy Usage by Day of Week")
plt.tight_layout()
plt.savefig("outputs/figures/weekly_pattern.png")
plt.close()

# -----------------------------
# ADF Test
# -----------------------------

print("\nRunning Augmented Dickey-Fuller Test...")

result = adfuller(df["Appliances"])

print("\nADF Statistic :", result[0])
print("P-value       :", result[1])

if result[1] < 0.05:
    print("Series is Stationary")
else:
    print("Series is NOT Stationary")

# -----------------------------
# ACF
# -----------------------------

plt.figure(figsize=(12,5))
plot_acf(df["Appliances"], lags=48)
plt.tight_layout()
plt.savefig("outputs/figures/acf.png")
plt.close()

# -----------------------------
# PACF
# -----------------------------

plt.figure(figsize=(12,5))
plot_pacf(df["Appliances"], lags=48)
plt.tight_layout()
plt.savefig("outputs/figures/pacf.png")
plt.close()

# -----------------------------
# Differencing
# -----------------------------

diff = df["Appliances"].diff().dropna()

plt.figure(figsize=(15,5))
plt.plot(diff)
plt.title("First Order Differencing")
plt.tight_layout()
plt.savefig("outputs/figures/differenced_series.png")
plt.close()

print("\nEDA Complete!")

print("\nGenerated Figures:")

files = [
    "time_series.png",
    "daily_pattern.png",
    "weekly_pattern.png",
    "acf.png",
    "pacf.png",
    "differenced_series.png",
]

for f in files:
    print("✔", f)