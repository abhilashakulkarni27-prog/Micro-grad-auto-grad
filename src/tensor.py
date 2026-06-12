import numpy as np 
import contextlib



no_grad_mode = False

@contextlib.contextmanager
def no_grad():
    global no_grad_mode
    no_grad_mode = True
    try:
        yield
    finally:
        no_grad_mode = False





def reduce_shape(grad, target_shape):
    initial_dimensions = list(grad.shape)
    final_dimensions = list(target_shape)

   
    while len(final_dimensions) < len(initial_dimensions):
        final_dimensions.insert(0, 1)

    
    for i, (target_dim, grad_dim) in enumerate(zip(final_dimensions, initial_dimensions)):
        if target_dim == 1 and grad_dim > 1:
            grad = grad.sum(axis=i, keepdims=True)

    
    return grad.reshape(target_shape)




class Tensor:
    def __init__(self, data, childs=None, operation="", required_grad=False):
        self.data = np.array(data, dtype=np.float64)
        self.required_grad = required_grad
        self.shape=self.data.shape
        if self.required_grad:             
            self.grad = np.zeros(self.data.shape,dtype=np.float64)
        else:
            self.grad = None
        if childs is None:
            self.children = []
        else:
            self.children = childs
        self.operation = operation
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor(data={self.data}, required_grad={self.required_grad})"

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, required_grad=self.required_grad)
        if (self.required_grad or other.required_grad) and not no_grad_mode:
            final = Tensor(self.data + other.data, [self, other], operation="+", required_grad=True)
            def _backward():
                if self.required_grad:
                    self.grad += reduce_shape(final.grad,self.shape)
                if other.required_grad:
                     other.grad += reduce_shape(final.grad,other.shape)
            final._backward = _backward
            return final
        else:
            return Tensor(self.data + other.data, operation="+")


    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        if (self.required_grad or other.required_grad) and not no_grad_mode:
            l = []
            l.append(self)
            l.append(other)
            final = Tensor(self.data * other.data, l, operation="*", required_grad=True)
            def _backward():
                if self.required_grad:
                    self.grad += reduce_shape(final.grad * other.data,self.shape)
                if other.required_grad:
                    other.grad += reduce_shape(final.grad * self.data,other.shape)
            final._backward = _backward
            return final
        else:
            final = Tensor(self.data * other.data, operation="*")
            return final

    def __radd__(self, other): 
        return self.__add__(other)

    def __rmul__(self, other): 
        return self.__mul__(other)

    def __neg__(self): 
        return self * -1

    def __sub__(self, other): 
        return self + (-other)

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        if self.required_grad and not no_grad_mode:
            final = Tensor(self.data**other, operation="**", required_grad=self.required_grad)
            final.children.append(self)
            def _backward():
                self.grad += final.grad * other * (self.data**(other - 1))
            final._backward = _backward
            return final
        else:
            final = Tensor(self.data**other, operation="**")
            return final

    def __truediv__(self, other): 
        return self * (other**-1)
    def __rtruediv__(self, other):
        return Tensor(other) / self
    def __rsub__(self, other):
        return Tensor(other) - self

    def relu(self):
        if self.required_grad and not no_grad_mode:
            final = Tensor(np.maximum(0, self.data), operation="relu", required_grad=self.required_grad)
            final.children.append(self)
            def _backward():
                self.grad += final.grad * (self.data > 0)  
            final._backward = _backward
            return final
        else:
            final = Tensor(np.maximum(0, self.data), operation="relu")
            return final

    def exp(self):
        if self.required_grad and not no_grad_mode:
            final = Tensor(np.exp(self.data), operation="exp", required_grad=True)
            final.children.append(self)
            def _backward():
                self.grad += final.grad * final.data
            final._backward = _backward
            return final
        else:
            final = Tensor(np.exp(self.data), operation="exp")
            return final

    def reshape(self, shape):
        try:
            if -1 in shape:
                shape = list(shape)
                total = np.prod(self.data.shape)
                known = np.prod([s for s in shape if s != -1])
                if total % known != 0:
                    raise ValueError(f"Cannot reshape Tensor of size {total} into shape {shape}")
                shape[shape.index(-1)] = total // known
                shape = tuple(shape)
            if self.required_grad and not no_grad_mode:
                final = Tensor(self.data.reshape(shape), operation="reshape", required_grad=self.required_grad)
                final.children.append(self)
                def _backward():
                    self.grad += final.grad.reshape(self.data.shape)
                final._backward = _backward
                return final
            else:
                final = Tensor(self.data.reshape(shape), operation="reshape")
                return final
        except Exception as e:
            print(f"Cannot reshape Tensor of shape {self.data.shape} to {shape}: {e}")

    def transpose(self):
        if self.required_grad and not no_grad_mode:
            final = Tensor(self.data.T, operation="transpose", required_grad=True)
            final.children.append(self)
            def _backward():
                self.grad += final.grad.T
            final._backward = _backward
            return final
        else:
            final = Tensor(self.data.T, operation="transpose")
            return final

    def __matmul__(self, other):
        if (self.required_grad or other.required_grad) and not no_grad_mode:
            final = Tensor(self.data @ other.data, [self, other], operation="@", required_grad=True)
            def _backward():
                if self.required_grad:
                    other_data = other.data
                    final_grad = final.grad
                    if other_data.ndim == 1:
                        other_data = other_data.reshape(-1, 1)  
                    if final_grad.ndim == 1:
                        final_grad = final_grad.reshape(-1, 1)  
                    grad_self = final_grad @ other_data.swapaxes(-1, -2)
                    self.grad += reduce_shape(grad_self, self.shape) 

                if other.required_grad:
                    self_data = self.data
                    final_grad = final.grad
                    if self_data.ndim == 1:
                        self_data = self_data.reshape(-1, 1)  
                    if final_grad.ndim == 1:
                        final_grad = final_grad.reshape(-1,1)  

                    grad_other = self_data.swapaxes(-1, -2) @ final_grad
                    other.grad += reduce_shape(grad_other.squeeze(), other.shape)

            final._backward = _backward
            return final
        else:
            final = Tensor(self.data @ other.data, operation="@")
            return final


    @staticmethod
    def ones(dimensions, required_grad=False):
        return Tensor(np.ones(dimensions), required_grad=required_grad)

    @staticmethod
    def zeros(dimensions, required_grad=False):
        return Tensor(np.zeros(dimensions), required_grad=required_grad)

    @staticmethod
    def randn(*dimensions, required_grad=False):
        return Tensor(np.random.randn(*dimensions), required_grad=required_grad)

    def sum(self, axis=None, keepdims=False):
        if axis is None:

            if self.required_grad and not no_grad_mode:
                final = Tensor(self.data.sum(), [self], operation="sum", required_grad=True)
                def _backward():
                    self.grad += np.ones_like(self.data) * final.grad
                final._backward = _backward
                return final
            else:
                return Tensor(self.data.sum(), [self], operation="sum")
        else:

            if self.required_grad and not no_grad_mode:
                final = Tensor(self.data.sum(axis=axis, keepdims=keepdims), 
                              [self], operation="sum", required_grad=True)
                def _backward():

                    axes = (axis,) if isinstance(axis, int) else axis
                    grad_expanded = final.grad
                    if not keepdims:
                        # Insert size‑1 dimensions at the reduced axes
                        for ax in sorted(axes):
                            grad_expanded = np.expand_dims(grad_expanded, axis=ax)
                    # Broadcast to the original shape
                    grad_expanded = np.broadcast_to(grad_expanded, self.data.shape)
                    self.grad += grad_expanded
                final._backward = _backward
                return final
            else:
                return Tensor(self.data.sum(axis=axis, keepdims=keepdims), 
                             [self], operation="sum")


    def _log(self):
        if self.required_grad and not no_grad_mode:
            final = Tensor(np.log(self.data), [self], operation="log",required_grad=True)
            def _backward():
                self.grad += final.grad * (1 / self.data)
            final._backward = _backward
            return final
        else :
            final = Tensor(np.log(self.data), [self], operation="log")
            return final

    def __getitem__(self, idx):   
        if self.required_grad and not no_grad_mode:
            final = Tensor(self.data[idx], [self], operation="index",required_grad=True)
            def _backward():
                self.grad[idx] += final.grad
            final._backward = _backward
            return final
        else :
            final = Tensor(self.data[idx], [self], operation="index")
            return final


    def backprop(self):
        if no_grad_mode:
            return

        if not self.required_grad:
            return

        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v.children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = np.ones(self.data.shape)
        for node in reversed(topo):
            if node.required_grad:  
                node._backward()


def log(x):
    return x._log()