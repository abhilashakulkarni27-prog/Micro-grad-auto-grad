import numpy as np
from .tensor import Tensor

class Layer:
    def __init__(self, input_dimension, output_dimension):
        self.weights = Tensor.randn(input_dimension, output_dimension, required_grad=True)
        self.bias = Tensor.randn(output_dimension, required_grad=True)
    def __call__(self, x):
        return x @ self.weights + self.bias
    def parameters(self):
        return [self.weights, self.bias]





def sigmoid(x):
    return 1 / (1 + (-x).exp())


def leaky_relu(x, alpha=0.01):
    return Tensor(np.where(x.data > 0, x.data, alpha * x.data), 
                  childs=[x], operation="leaky_relu", required_grad=x.required_grad)


def softmax(x):
    e = x.exp()
    return e / e.sum(axis=-1, keepdims=True)




