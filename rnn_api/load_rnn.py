
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# ==================================
# 1. LOAD DATASET
# ==================================

df = pd.read_csv("stock_data.csv")

df = df.iloc[2:].copy()
df.rename(columns={"Price": "Date"}, inplace=True)

df["Date"] = pd.to_datetime(df["Date"])

df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

df = df.dropna(subset=["Date", "Close"])
df.reset_index(drop=True, inplace=True)

prices = df["Close"].values.reshape(-1, 1)

# ==================================
# 2. LOAD SAVED SCALER
# ==================================

scaler = joblib.load("dell_scaler.pkl")

scaled_data = scaler.transform(prices)

print("Scaler loaded successfully!")

# ==================================
# 3. CREATE TEST SEQUENCES
# ==================================

sequence_length = 30

split_index = int(len(prices) * 0.8)

X = []
y = []
target_indices = []

for i in range(sequence_length, len(scaled_data)):

    X.append(scaled_data[i-sequence_length:i])

    y.append(scaled_data[i])

    target_indices.append(i)

X = np.array(X)
y = np.array(y)
target_indices = np.array(target_indices)

test_mask = target_indices >= split_index

X_test = torch.tensor(
    X[test_mask],
    dtype=torch.float32
)

y_test = torch.tensor(
    y[test_mask],
    dtype=torch.float32
)

# ==================================
# 4. DEFINE RNN ARCHITECTURE
# ==================================

class StockRNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(64, 1)

    def forward(self, x):

        output, hidden = self.rnn(x)

        output = output[:, -1, :]

        output = self.fc(output)

        return output

# ==================================
# 5. LOAD SAVED MODEL
# ==================================

model = StockRNN()

model.load_state_dict(
    torch.load(
        "dell_rnn_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("RNN model loaded successfully!")

# ==================================
# 6. PREDICT TEST DATA
# ==================================

with torch.no_grad():

    predictions = model(X_test)

# ==================================
# 7. CONVERT TO ORIGINAL PRICES
# ==================================

predicted_prices = scaler.inverse_transform(
    predictions.numpy()
)

actual_prices = scaler.inverse_transform(
    y_test.numpy()
)

# ==================================
# 8. DISPLAY PREDICTIONS
# ==================================

results = pd.DataFrame({

    "Actual Price": actual_prices.flatten(),

    "Predicted Price": predicted_prices.flatten()

})

print("\nActual vs Predicted Stock Prices:")

print(results.tail(20).to_string(index=False))

# ==================================
# 9. MODEL PERFORMANCE
# ==================================

mae = np.mean(
    np.abs(predicted_prices - actual_prices)
)

rmse = np.sqrt(
    np.mean((predicted_prices - actual_prices) ** 2)
)

print("\nModel Performance")

print("MAE:", mae)

print("RMSE:", rmse)

# ==================================
# 10. NEXT DAY PREDICTION
# ==================================

last_sequence = torch.tensor(
    scaled_data[-sequence_length:],
    dtype=torch.float32
).unsqueeze(0)

with torch.no_grad():

    next_prediction = model(last_sequence)

next_price = scaler.inverse_transform(
    next_prediction.numpy()
)

print("\nPredicted Next Closing Price:")

print(next_price[0][0])

# ==================================
# 11. PLOT GRAPH
# ==================================

plt.figure(figsize=(12, 6))

plt.plot(
    actual_prices,
    label="Actual Price"
)

plt.plot(
    predicted_prices,
    label="Predicted Price"
)

plt.title("Dell Stock Prediction using Saved RNN")

plt.xlabel("Trading Days")

plt.ylabel("Closing Price")

plt.legend()

plt.grid()

plt.show()
