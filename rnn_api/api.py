
from fastapi import FastAPI, HTTPException
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib

from datetime import date
from pydantic import BaseModel

# ==================================
# 1. CREATE FASTAPI APPLICATION
# ==================================

app = FastAPI(
    title="Dell Stock Prediction API",
    description="Stock price prediction using PyTorch RNN",
    version="1.0"
)

class DateRequest(BaseModel):
    prediction_date: date

# ==================================
# 2. DEFINE RNN MODEL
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
# 3. LOAD SAVED MODEL AND SCALER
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

scaler = joblib.load("dell_scaler.pkl")

print("RNN model loaded successfully!")
print("Scaler loaded successfully!")


# ==================================
# 4. LOAD AND PREPROCESS DATASET
# ==================================

df = pd.read_csv("stock_data.csv")

df = df.iloc[2:].copy()

df.rename(columns={"Price": "Date"}, inplace=True)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df["Close"] = pd.to_numeric(
    df["Close"],
    errors="coerce"
)

df = df.dropna(subset=["Date", "Close"])

df.reset_index(drop=True, inplace=True)

prices = df["Close"].values.reshape(-1, 1)

scaled_data = scaler.transform(prices)

sequence_length = 30

split_index = int(len(prices) * 0.8)


# ==================================
# 5. CREATE TEST SEQUENCES
# ==================================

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

y_test = y[test_mask]

test_indices = target_indices[test_mask]

test_dates = df["Date"].iloc[test_indices].reset_index(drop=True)


# ==================================
# 6. PREDICTION FUNCTION
# ==================================

def get_predictions():

    with torch.no_grad():

        predictions = model(X_test)

    predicted_prices = scaler.inverse_transform(
        predictions.numpy()
    )

    actual_prices = scaler.inverse_transform(
        y_test
    )

    results = []

    for i in range(len(test_indices)):

        results.append({

            "date": test_dates.iloc[i].strftime("%Y-%m-%d"),

            "actual_price": round(float(actual_prices[i][0]), 2),

            "predicted_price": round(float(predicted_prices[i][0]), 2)

        })

    return results, predicted_prices, actual_prices


# ==================================
# 7. HOME API
# ==================================

@app.get("/")

def home():

    return {
        "message": "Dell Stock Prediction API is running",
        "model": "PyTorch RNN",
        "status": "Success"
    }


# ==================================
# 8. GET STOCK PREDICTIONS
# ==================================

@app.get("/predictions")

def predictions(limit: int = 20):

    if limit < 1 or limit > 1000:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 1000"
        )

    results, _, _ = get_predictions()

    return {
        "total_predictions": len(results),
        "predictions": results[-limit:]
    }


# ==================================
# 9. NEXT DAY PREDICTION
# ==================================

@app.get("/next-day")

def next_day_prediction():

    last_sequence = torch.tensor(
        scaled_data[-sequence_length:],
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        next_prediction = model(last_sequence)

    next_price = scaler.inverse_transform(
        next_prediction.numpy()
    )

    last_date = df["Date"].iloc[-1]

    next_date = last_date + pd.offsets.BDay(1)

    return {

        "last_available_date": last_date.strftime("%Y-%m-%d"),

        "prediction_date": next_date.strftime("%Y-%m-%d"),

        "predicted_closing_price": round(
            float(next_price[0][0]), 2
        )

    }


# ==================================
# 10. MODEL PERFORMANCE
# ==================================

@app.get("/metrics")

def model_metrics():

    _, predicted_prices, actual_prices = get_predictions()

    mae = np.mean(
        np.abs(predicted_prices - actual_prices)
    )

    rmse = np.sqrt(
        np.mean((predicted_prices - actual_prices) ** 2)
    )

    return {

        "MAE": round(float(mae), 4),

        "RMSE": round(float(rmse), 4)

    }



# ==================================
# 12. POST API - PREDICT USING USER DATE
# ==================================

@app.post("/predict-date")

def predict_by_date(request: DateRequest):

    requested_date = pd.Timestamp(request.prediction_date)

    last_date = df["Date"].iloc[-1]

    # Case 1: Date exists in the dataset
    if requested_date <= last_date:

        matching_indices = df.index[
            df["Date"].dt.normalize() == requested_date
        ].tolist()

        if not matching_indices:
            raise HTTPException(
                status_code=404,
                detail="Date not found in stock dataset"
            )

        target_index = matching_indices[0]

        # Only allow test-period dates
        if target_index < split_index:
            raise HTTPException(
                status_code=400,
                detail="Choose a date from the test period"
            )

        if target_index < sequence_length:
            raise HTTPException(
                status_code=400,
                detail="Not enough historical data"
            )

        input_sequence = scaled_data[
            target_index-sequence_length:target_index
        ]

        prediction_type = "Historical test-period prediction"

    # Case 2: Future date
    else:

        if requested_date <= last_date:
            raise HTTPException(
                status_code=400,
                detail="Invalid prediction date"
            )

        if requested_date.weekday() >= 5:
            raise HTTPException(
                status_code=400,
                detail="Please enter a weekday"
            )

        input_sequence = scaled_data[-sequence_length:].copy()

        # Predict recursively until requested date
        future_dates = pd.bdate_range(
            start=last_date + pd.offsets.BDay(1),
            end=requested_date
        )

        if len(future_dates) == 0 or future_dates[-1] != requested_date:
            raise HTTPException(
                status_code=400,
                detail="Invalid prediction date"
            )

        prediction_type = "Future forecast"

        for current_date in future_dates:

            input_tensor = torch.tensor(
                input_sequence,
                dtype=torch.float32
            ).unsqueeze(0)

            with torch.no_grad():
                prediction = model(input_tensor)

            predicted_value = prediction.item()

            input_sequence = np.vstack([
                input_sequence[1:],
                [[predicted_value]]
            ])

        return {
            "prediction_date": request.prediction_date.isoformat(),
            "predicted_closing_price": round(
                float(scaler.inverse_transform(
                    [[predicted_value]]
                )[0][0]), 2
            ),
            "prediction_type": prediction_type
        }

    # Generate prediction for an existing test-period date
    input_tensor = torch.tensor(
        input_sequence,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        prediction = model(input_tensor)

    predicted_price = scaler.inverse_transform(
        prediction.numpy()
    )[0][0]

    return {
        "prediction_date": request.prediction_date.isoformat(),
        "predicted_closing_price": round(
            float(predicted_price), 2
        ),
        "prediction_type": prediction_type
    }


