import numpy as np

def optimiser(list_of_weights, learning_rate):
    for i in list_of_weights:
        i.data += -learning_rate * i.grad


def zero_grad(list_of_weights):
    for i in list_of_weights:
        i.grad = np.zeros(i.data.shape)