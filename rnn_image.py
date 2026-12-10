
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, SimpleRNN, Dense, Dropout

# 1. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Each image has 28 time steps and 28 features
print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)

# 3. Build the RNN model
model = Sequential([
    Input(shape=(28, 28)),

    SimpleRNN(128, activation="tanh", return_sequences=True),
    Dropout(0.2),

    SimpleRNN(64, activation="tanh"),
    Dropout(0.2),

    Dense(32, activation="relu"),
    Dense(10, activation="softmax")
])

# 4. Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Display model architecture
model.summary()

# 6. Train the model
history = model.fit(
    x_train,
    y_train,
    epochs=20,
    batch_size=128,
    validation_split=0.2
)

# 7. Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# 8. Predict a test image
predictions = model.predict(x_test[:10])

for i in range(10):
    predicted_digit = np.argmax(predictions[i])

    print(
        "Actual:", y_test[i],
        "Predicted:", predicted_digit
    )

# 9. Display predictions
plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(
        f"Actual: {y_test[i]}\nPredicted: {np.argmax(predictions[i])}"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# 10. Accuracy graph
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("SimpleRNN Accuracy")
plt.legend()
plt.show()
