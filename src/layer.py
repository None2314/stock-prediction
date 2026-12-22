
import numpy as np
from src.neuron import Neuron


class Layer:

    def __init__(self, input_size, neuron_count, activation="relu"):
        self.neurons = [
            Neuron(input_size, activation)
            for _ in range(neuron_count)
        ]

    def forward(self, inputs):
        outputs = []

        for neuron in self.neurons:
            output = neuron.forward(inputs)
            outputs.append(output)

        return np.array(outputs).T

    def backward(self, inputs, grad_output):
        gradients = []

        for i, neuron in enumerate(self.neurons):
            grad = neuron.backward(inputs, grad_output[:, i])
            gradients.append(grad)

        return np.sum(gradients, axis=0)

    def update(self, learning_rate):
        for neuron in self.neurons:
            neuron.update(learning_rate)
