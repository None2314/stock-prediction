
import numpy as np


class Neuron:

    def __init__(self, input_size, activation="relu"):
        self.activation_type = activation

        # Weight initialization
        if activation == "relu":
            self.w = np.random.randn(input_size) * np.sqrt(2 / input_size)
        else:
            self.w = np.random.randn(input_size) * np.sqrt(1 / input_size)

        self.b = 0.0

    def forward(self, inputs):
        self.z = np.dot(inputs, self.w) + self.b
        return self.activation(self.z)

    def activation(self, x):
        if self.activation_type == "relu":
            return np.maximum(0, x)

        return x

    def backward(self, inputs, grad_output):
        # Derivative of activation function
        if self.activation_type == "relu":
            dz = grad_output * (self.z > 0)
        else:
            dz = grad_output

        # Gradients of weights and bias
        self.dw = np.dot(inputs.T, dz) / inputs.shape[0]
        self.db = np.mean(dz)

        # Gradient propagated to previous layer
        grad_inputs = dz[:, np.newaxis] * self.w

        return grad_inputs

    def update(self, learning_rate):
        self.w -= learning_rate * self.dw
        self.b -= learning_rate * self.db