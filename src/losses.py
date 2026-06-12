from .tensor import Tensor

def log(x):
    return x._log()

def squared_error(output_tensor, expected_tensor):
    return ((output_tensor - expected_tensor) ** 2).sum() / output_tensor.data.size

def cross_entropy(predicted, expected):
    return -(expected * log(predicted)).sum()