import numpy as np
from src.neuron import Neuron

class Layer:

    def __init__(self, input_size, neuron_count):
        self.neurons = [Neuron(input_size) for _ in range(neuron_count)]

    def forward(self, inputs):
        outputs = []
        for neuron in self.neurons:
            output = neuron.forward(inputs)
            outputs.append(output)
        return np.array(outputs).T