## TensorGrad

A lightweight tensor-based automatic differentiation framework built from scratch using NumPy.

TensorGrad implements computational graphs, backpropagation, neural network layers, activation functions, loss functions, and gradient-based optimization without relying on deep learning frameworks such as PyTorch or TensorFlow.

The project was created to understand and implement the core ideas behind modern deep learning systems from first principles.


## Project Structure

```text
src/
├── tensor.py
├── nn.py
├── losses.py
├── optim.py
└── __init__.py
```

### tensor.py

The core of the framework.

Contains:

* The `Tensor` class
* Computational graph construction
* Automatic differentiation
* Backpropagation
* Tensor operations such as:

  * Addition
  * Multiplication
  * Matrix multiplication
  * ReLU
  * Exponential
  * Logarithm
  * Reshape
  * Transpose
  * Summation

Every operation records its dependencies and gradient computation, allowing gradients to be propagated through the graph during training.

---

### nn.py

Neural network building blocks.

Contains:

* Fully connected (`Layer`) implementation
* Activation functions:

  * Sigmoid
  * Leaky ReLU
  * Softmax

These components are built on top of the Tensor class.

---

### losses.py

Loss functions used during training.

Contains:

* Mean Squared Error (MSE)
* Cross Entropy Loss

Loss functions produce scalar tensors that can be differentiated through backpropagation.

---

### optim.py

Optimization utilities.

Contains:

* Gradient descent optimizer
* Gradient reset utilities (`zero_grad`)

Responsible for updating model parameters using computed gradients.

---

### **init**.py

Package entry point.

Re-exports the framework's public API so users can simply write:

```python
from src import *
```

instead of importing from individual modules.
