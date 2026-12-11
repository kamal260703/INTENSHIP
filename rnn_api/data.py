import yfinance as yf
import pandas as pd

# Stock symbol
ticker = "DELL"

# Download historical data
data = yf.download(
    ticker,
    period="1y",
    interval="1d",
    auto_adjust=True
)

# Display first 5 rows
print(data.head())

# Save as CSV
data.to_csv("stock_data.csv")

print("Stock data downloaded successfully!")