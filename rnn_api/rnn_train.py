
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader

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

print("Dataset loaded successfully!")
print("Total records:", len(prices))

# ==================================
# 2. NORMALIZE DATA
# ==================================

split_index = int(len(prices) * 0.8)

scaler = MinMaxScaler()

scaler.fit(prices[:split_index])

scaled_data = scaler.transform(prices)

# ==================================
# 3. CREATE SEQUENCES
# ==================================

sequence_length = 30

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

# ==================================
# 4. SPLIT TRAINING AND TESTING DATA
# ==================================

train_mask = target_indices < split_index
test_mask = target_indices >= split_index

X_train = torch.tensor(X[train_mask], dtype=torch.float32)
y_train = torch.tensor(y[train_mask], dtype=torch.float32)

X_test = torch.tensor(X[test_mask], dtype=torch.float32)
y_test = torch.tensor(y[test_mask], dtype=torch.float32)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==================================
# 5. DATALOADER
# ==================================

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# ==================================
# 6. BUILD RNN MODEL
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
# 7. INITIALIZE MODEL
# ==================================

model = StockRNN()

print(model)

# ==================================
# 8. LOSS AND OPTIMIZER
# ==================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# ==================================
# 9. TRAIN MODEL
# ==================================

epochs = 50

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        predictions = model(batch_X)

        loss = criterion(predictions, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {avg_loss:.6f}"
        )

# ==================================
# 10. SAVE MODEL AND SCALER
# ==================================

torch.save(
    model.state_dict(),
    "dell_rnn_model.pth"
)

joblib.dump(
    scaler,
    "dell_scaler.pkl"
)

print("\nModel saved successfully!")
print("Scaler saved successfully!")

# ==================================
# 11. EVALUATE MODEL
# ==================================

model.eval()

with torch.no_grad():

    predictions = model(X_test)

    test_loss = criterion(predictions, y_test)

print("\nTest Loss:", test_loss.item())

# Convert normalized values to original prices

predicted_prices = scaler.inverse_transform(
    predictions.numpy()
)

actual_prices = scaler.inverse_transform(
    y_test.numpy()
)

mae = np.mean(
    np.abs(predicted_prices - actual_prices)
)

rmse = np.sqrt(
    np.mean((predicted_prices - actual_prices) ** 2)
)

print("MAE:", mae)
print("RMSE:", rmse)

# ==================================
# 12. NEXT DAY PREDICTION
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

print("\nPredicted Next Closing Price:", next_price[0][0])

# ==================================
# 13. PLOT RESULTS
# ==================================

plt.figure(figsize=(12, 6))

plt.plot(actual_prices, label="Actual Price")

plt.plot(predicted_prices, label="Predicted Price")

plt.title("Stock Prediction using PyTorch RNN")

plt.xlabel("Trading Days")

plt.ylabel("Closing Price")

plt.legend()

plt.grid()

plt.show()
