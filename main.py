
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np

from src.neural_network import NeuralNetwork


# ==========================================
# 1. Download data
# ==========================================

ticker = yf.Ticker("NVDA")

data = ticker.history(
    period="20y",
    interval="1d",
    auto_adjust=True
)

print(data.head())
print(data.info())


# ==========================================
# 2. Plot stock prices
# ==========================================

prices = data["Close"].values

plt.figure(figsize=(12, 6))
plt.plot(data.index, prices)

plt.title("NVIDIA Stock Price")
plt.xlabel("Date")
plt.ylabel("Adjusted Price (USD)")
plt.grid(True)
plt.show()


# ==========================================
# 3. Calculate daily returns
# ==========================================

returns = prices[1:] / prices[:-1] - 1


# ==========================================
# 4. Chronological train/validation/test split
# ==========================================

n = len(returns)

train_size = int(0.7 * n)
val_size = int(0.15 * n)

train = returns[:train_size]

validation = returns[
    train_size:train_size + val_size
]

test = returns[
    train_size + val_size:
]


# ==========================================
# 5. Standardization
# ==========================================

mean_val = train.mean()
std_val = train.std()

if std_val == 0:
    raise ValueError("Training standard deviation is zero.")

train_norm = (train - mean_val) / std_val

validation_norm = (
    validation - mean_val
) / std_val

test_norm = (
    test - mean_val
) / std_val


# ==========================================
# 6. Create sequences
# ==========================================


def create_sequences(data, window_size=30):
    X = []
    y = []

    for i in range(window_size, len(data)):

        window = data[i-window_size:i]

        features = [
            *window,
            np.sum(window[-5:]),
            np.sum(window[-10:]),
            np.std(window[-5:]),
            np.std(window[-10:]),
            np.mean(window[-10:])
        ]

        X.append(features)
        y.append(data[i])

    return np.array(X), np.array(y)



# Training
x_train, y_train = create_sequences(train_norm)


# Validation
validation_data = np.concatenate((
    train_norm[-30:],
    validation_norm
))

x_val, y_val = create_sequences(validation_data)


# Test
test_data = np.concatenate((
    validation_norm[-30:],
    test_norm
))

x_test, y_test = create_sequences(test_data)


# ==========================================
# 7. Check dimensions
# ==========================================

print("\nDataset shapes:")

print("X train:", x_train.shape)
print("Y train:", y_train.shape)

print("X validation:", x_val.shape)
print("Y validation:", y_val.shape)

print("X test:", x_test.shape)
print("Y test:", y_test.shape)


# ==========================================
# 8. Neural network initialization
# ==========================================

np.random.seed(42)




# ==========================================
# 9. Network configuration
# ==========================================

network = NeuralNetwork([35, 8, 1])
epochs = 300
batch_size = 32
learning_rate = 0.001

train_losses = []
val_losses = []

best_val_loss = float("inf")
best_weights = None
patience = 20
epochs_without_improvement = 0

# ==========================================
# 10. Training
# ==========================================

for epoch in range(epochs):

    indices = np.random.permutation(len(x_train))

    x_shuffled = x_train[indices]
    y_shuffled = y_train[indices]

    epoch_loss = 0
    batches = 0

    for i in range(0, len(x_train), batch_size):

        X_batch = x_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]

        loss = network.train_step(
            X_batch,
            y_batch,
            learning_rate
        )

        epoch_loss += loss
        batches += 1

    epoch_loss /= batches

    # Validation
    predictions_norm = network.predict(x_val)

    val_loss = np.mean(
        (predictions_norm - y_val) ** 2
    )

    train_losses.append(epoch_loss)
    val_losses.append(val_loss)

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch}: "
            f"Train Loss = {epoch_loss:.6f}, "
            f"Val Loss = {val_loss:.6f}"
    )

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss

        best_weights = [
            [
                (neuron.w.copy(), neuron.b)
                for neuron in layer.neurons
            ]
            for layer in network.layers
        ]

        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print("Early stopping!")
        break


# ==========================================
# 11. Validation predictions
# ==========================================

predictions_norm = network.predict(x_val)

# Convert standardized predictions to returns
predictions_returns = (
    predictions_norm * std_val + mean_val
)

actual_returns = y_val * std_val + mean_val


# ==========================================
# 12. Reconstruct prices
# ==========================================

# Previous real price for each validation target
validation_start = train_size

previous_prices = prices[
    validation_start - 1:
    validation_start - 1 + len(y_val)
]

predictions_real = previous_prices * (
    1 + predictions_returns
)

actual_prices = previous_prices * (
    1 + actual_returns
)


# ==========================================
# 13. Evaluation
# ==========================================

mae = np.mean(
    np.abs(predictions_real - actual_prices)
)

# Baseline: predict zero return
baseline_predictions = previous_prices

baseline_mae = np.mean(
    np.abs(baseline_predictions - actual_prices)
)

print("\nValidation results:")
print("Neural Network MAE:", mae)
print("Baseline MAE:", baseline_mae)


# ==========================================
# 14. Loss curves
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()

plt.show()


# ==========================================
# 15. Distribution of returns
# ==========================================

plt.figure(figsize=(12, 5))

plt.hist(
    y_train,
    bins=50,
    alpha=0.6,
    label="Training"
)

plt.hist(
    y_val,
    bins=50,
    alpha=0.6,
    label="Validation"
)

plt.title("Distribution of Standardized Daily Returns")
plt.xlabel("Standardized Return")
plt.ylabel("Frequency")
plt.legend()
plt.grid()

plt.show()


# ==========================================
# 16. Statistics
# ==========================================

print("\nTRAINING:")
print("Mean:", np.mean(y_train))
print("Std:", np.std(y_train))
print("Min:", np.min(y_train))
print("Max:", np.max(y_train))

print("\nVALIDATION:")
print("Mean:", np.mean(y_val))
print("Std:", np.std(y_val))
print("Min:", np.min(y_val))
print("Max:", np.max(y_val))



# ==========================================
# Test evaluation
# ==========================================

test_predictions_norm = network.predict(x_test)

test_predictions_returns = (
    test_predictions_norm * std_val + mean_val
)

actual_test_returns = y_test * std_val + mean_val

test_start = train_size + val_size



previous_test_prices = prices[
    test_start - 1:
    test_start - 1 + len(y_test)
]

test_predictions_real = previous_test_prices * (
    1 + test_predictions_returns
)

actual_test_prices = previous_test_prices * (
    1 + actual_test_returns
)

test_mae = np.mean(
    np.abs(test_predictions_real - actual_test_prices)
)

test_baseline_mae = np.mean(
    np.abs(previous_test_prices - actual_test_prices)
)

print("\nTEST RESULTS:")
print("Neural Network MAE:", test_mae)
print("Baseline MAE:", test_baseline_mae)



# Directional accuracy

predicted_direction = test_predictions_returns > 0
actual_direction = actual_test_returns > 0

directional_accuracy = np.mean(
    predicted_direction == actual_direction
)

baseline_direction = np.mean(
    actual_test_returns > 0
)

print("\nDirectional Accuracy:")
print("Neural Network:", directional_accuracy)
print("Baseline:", max(baseline_direction, 1 - baseline_direction))

correct = predicted_direction == actual_direction

print("Correct predictions:", np.sum(correct))
print("Incorrect predictions:", np.sum(~correct))

positive_accuracy = np.mean(
    predicted_direction[actual_direction] == True
)

negative_accuracy = np.mean(
    predicted_direction[~actual_direction] == False
)

print("Positive direction accuracy:", positive_accuracy)
print("Negative direction accuracy:", negative_accuracy)