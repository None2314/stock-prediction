import numpy as np

class Neuron:

    def __init__(self, input_size):
        self.w = np.array([
            np.random.uniform(-1, 1)
            for _ in range(input_size)
        ])
        self.b = np.random.uniform(-1, 1)

    def forward(self, inputs):
        z = np.dot(inputs, self.w) + self.b
        return self.activation(z)
    
    def activation(self, x):
        return np.maximum(0, x)

    def train_step(self, inputs, y_true, learning_rate=0.01):
        z = np.dot(inputs, self.w) + self.b
        y_pred = self.activation(z)

        loss = np.mean((y_pred - y_true) ** 2)

        dz = 2 * (y_pred - y_true) * (z > 0)

        dw = np.mean(dz[:, np.newaxis] * inputs, axis=0)
        db = np.mean(dz)

        self.w -= learning_rate * dw
        self.b -= learning_rate * db

        return loss