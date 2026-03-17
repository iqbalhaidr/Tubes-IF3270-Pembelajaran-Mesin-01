import numpy as np

# Reference: https://github.com/karpathy/micrograd

class Tensor:
    def __init__(self, data, track_grad=True, label=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.track_grad = track_grad
        self.label = label
        self._propagate_grad = lambda: None
        self._parents = set()

    @staticmethod
    def _reduce_broadcast(gradient, target_shape):
        res_grad = gradient
        while res_grad.ndim > len(target_shape):
            res_grad = res_grad.sum(axis=0)
        for i, (g_dim, t_dim) in enumerate(zip(res_grad.shape, target_shape)):
            if t_dim == 1:
                res_grad = res_grad.sum(axis=i, keepdims=True)
        return res_grad

    # Basic Arithmetic
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, track_grad=False)
        result = Tensor(self.data + other.data)
        result._parents = {self, other}

        def _propagate_grad():
            if self.track_grad:
                self.grad += self._reduce_broadcast(result.grad, self.data.shape)
            if other.track_grad:
                other.grad += self._reduce_broadcast(result.grad, other.data.shape)

        result._propagate_grad = _propagate_grad
        return result

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return Tensor(other, track_grad=False) + (-self)

    def __neg__(self):
        result = Tensor(-self.data)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad -= result.grad

        result._propagate_grad = _propagate_grad
        return result

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, track_grad=False)
        result = Tensor(self.data * other.data)
        result._parents = {self, other}

        def _propagate_grad():
            if self.track_grad:
                local_grad = result.grad * other.data
                self.grad += self._reduce_broadcast(local_grad, self.data.shape)
            if other.track_grad:
                local_grad = result.grad * self.data
                other.grad += self._reduce_broadcast(local_grad, other.data.shape)

        result._propagate_grad = _propagate_grad
        return result

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, track_grad=False)
        result = Tensor(self.data / other.data)
        result._parents = {self, other}

        def _propagate_grad():
            if self.track_grad:
                local_grad = result.grad / other.data
                self.grad += self._reduce_broadcast(local_grad, self.data.shape)
            if other.track_grad:
                local_grad = -result.grad * self.data / (other.data ** 2)
                other.grad += self._reduce_broadcast(local_grad, other.data.shape)

        result._propagate_grad = _propagate_grad
        return result

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, track_grad=False)
        result = Tensor(self.data @ other.data)
        result._parents = {self, other}

        def _propagate_grad():
            if self.track_grad:
                self.grad += result.grad @ other.data.T
            if other.track_grad:
                other.grad += self.data.T @ result.grad

        result._propagate_grad = _propagate_grad
        return result

    def __pow__(self, exponent):
        result = Tensor(self.data ** exponent)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += exponent * (self.data ** (exponent - 1)) * result.grad

        result._propagate_grad = _propagate_grad
        return result

    # Reduction Operations
    def sum(self, axis=None, keepdims=False):
        result = Tensor(self.data.sum(axis=axis, keepdims=keepdims))
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                g = result.grad
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis=axis)
                self.grad += np.broadcast_to(g, self.data.shape)

        result._propagate_grad = _propagate_grad
        return result

    def mean(self, axis=None, keepdims=False):
        num_elements = self.data.size if axis is None else self.data.shape[axis]
        result = Tensor(self.data.mean(axis=axis, keepdims=keepdims))
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                g = result.grad / num_elements
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis=axis)
                self.grad += np.broadcast_to(g, self.data.shape)

        result._propagate_grad = _propagate_grad
        return result

    # Activation & Math Functions
    def relu(self):
        result = Tensor(np.maximum(0, self.data))
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += (self.data > 0).astype(float) * result.grad

        result._propagate_grad = _propagate_grad
        return result

    def leaky_relu(self, alpha=0.01):
        result = Tensor(np.where(self.data > 0, self.data, alpha * self.data))
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                local_grad = np.where(self.data > 0, 1.0, alpha)
                self.grad += local_grad * result.grad

        result._propagate_grad = _propagate_grad
        return result

    def elu(self, alpha=1.0):
        val = np.where(self.data > 0, self.data, alpha * (np.exp(np.clip(self.data, -500, 0)) - 1.0))
        result = Tensor(val)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                local_grad = np.where(self.data > 0, 1.0, val + alpha)
                self.grad += local_grad * result.grad

        result._propagate_grad = _propagate_grad
        return result

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        result = Tensor(s)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += s * (1.0 - s) * result.grad

        result._propagate_grad = _propagate_grad
        return result

    def tanh(self):
        t = np.tanh(self.data)
        result = Tensor(t)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += (1.0 - t ** 2) * result.grad

        result._propagate_grad = _propagate_grad
        return result

    def softmax(self):
        shifted = self.data - np.max(self.data, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        result = Tensor(probs)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                dot_product = np.sum(result.grad * probs, axis=-1, keepdims=True)
                self.grad += probs * (result.grad - dot_product)

        result._propagate_grad = _propagate_grad
        return result

    def log(self):
        eps = 1e-12
        result = Tensor(np.log(np.clip(self.data, eps, None)))
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += result.grad / np.clip(self.data, eps, None)

        result._propagate_grad = _propagate_grad
        return result

    def exp(self):
        e = np.exp(self.data)
        result = Tensor(e)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += e * result.grad

        result._propagate_grad = _propagate_grad
        return result

    def sqrt(self):
        s = np.sqrt(self.data)
        result = Tensor(s)
        result._parents = {self}

        def _propagate_grad():
            if self.track_grad:
                self.grad += 0.5 / np.maximum(s, 1e-12) * result.grad

        result._propagate_grad = _propagate_grad
        return result

    # Backpropagation Method
    def backward(self):
        if self.data.size != 1:
            raise ValueError("Backward pass need a scalar.")

        ordered_nodes = []
        visited = set()

        def _traverse_graph(node):
            if node not in visited:
                visited.add(node)
                for parent in node._parents:
                    _traverse_graph(parent)
                ordered_nodes.append(node)

        _traverse_graph(self)

        self.grad = np.ones_like(self.data)

        for node in reversed(ordered_nodes):
            node._propagate_grad()

    # Utility Methods
    def reset_grad(self):
        self.grad = np.zeros_like(self.data)

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        return self.data.T

    def numpy(self):
        return self.data.copy()

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, label='{self.label}')"