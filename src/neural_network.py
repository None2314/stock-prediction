
import numpy as np
from src.layer import Layer


class NeuralNetwork:

    def __init__(self, layer_sizes):
        if len(layer_sizes) < 2:
            raise ValueError("Network must have at least an input and output layer.")

        if any(size <= 0 for size in layer_sizes):
            raise ValueError("All layer sizes must be positive.")

        self.layers = []

        for i in range(len(layer_sizes) - 1):
            input_size = layer_sizes[i]
            neuron_count = layer_sizes[i + 1]

            # Hidden layers use ReLU.
            # Output layer uses linear activation.
            if i == len(layer_sizes) - 2:
                activation = "linear"
            else:
                activation = "relu"

            layer = Layer(input_size, neuron_count, activation)
            self.layers.append(layer)

    def forward(self, inputs):
        activations = [inputs]

        for layer in self.layers:
            inputs = layer.forward(inputs)
            activations.append(inputs)

        return inputs, activations

    def backward(self, activations, y_true):
        y_pred = activations[-1]

        y_true = np.asarray(y_true)

        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Expected y_true shape {y_pred.shape}, "
                f"got {y_true.shape}"
            )

        # Derivative of MSE
        grad = 2 * (y_pred - y_true) / y_pred.shape[1]

        # Propagate gradients backwards
        for i in reversed(range(len(self.layers))):
            grad = self.layers[i].backward(
                activations[i],
                grad
            )

    def update(self, learning_rate):
        for layer in self.layers:
            layer.update(learning_rate)

    def train_step(self, inputs, y_true, learning_rate=0.01):
        y_pred, activations = self.forward(inputs)

        y_true = np.asarray(y_true)

        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Expected y_true shape {y_pred.shape}, "
                f"got {y_true.shape}"
            )

        loss = np.mean((y_pred - y_true) ** 2)

        self.backward(activations, y_true)

        self.update(learning_rate)

        return loss

    def predict(self, inputs):
        y_pred, _ = self.forward(inputs)
        return y_pred.reshape(-1)
