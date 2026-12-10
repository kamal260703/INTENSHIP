
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# 1. Training data
# Input sequences
X = np.array([
    [[1], [2], [3]],
    [[2], [3], [4]],
    [[3], [4], [5]],
    [[4], [5], [6]],
    [[5], [6], [7]]
], dtype=np.float32)

# Expected output
y = np.array([4, 5, 6, 7, 8], dtype=np.float32)

# 2. Create RNN model
model = Sequential([
    SimpleRNN(50, activation="tanh", input_shape=(3, 1)),
    Dense(1)
])

# 3. Compile the model
model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

# 4. Train the model
model.fit(X, y, epochs=200, verbose=0)

# 5. Test the model
test_input = np.array([[[6], [7], [8]]], dtype=np.float32)

prediction = model.predict(test_input, verbose=0)

print("Input sequence:", [6, 7, 8])
print("Predicted next number:", prediction[0][0])
