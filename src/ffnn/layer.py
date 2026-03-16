import numpy as np
from typing import Optional, Callable
from . import activation as act_module
from .normalization import RMSNorm

ACTIVATION_MAP = {
    'linear': act_module.linear,
    'relu': act_module.ReLU,
    'sigmoid': act_module.sigmoid,
    'tanh': act_module.tanh,
    'softmax': act_module.softmax,
    'leaky_relu': act_module.leaky_relu,
    'elu': act_module.elu
}

class Layer:
    def __init__(self, n_inputs: int, n_units: int, activation: str = 'linear', use_norm: bool = False):
        self.n_inputs = n_inputs
        self.n_units = n_units
        self.activation_name = activation.lower()

        if self.activation_name not in ACTIVATION_MAP:
            raise ValueError(
                f"Unknown activation '{activation}'. "
                f"Available: {list(ACTIVATION_MAP.keys())}"
            )
        self.activation_fn: Callable = ACTIVATION_MAP[self.activation_name]

        # Weights are set externally by FFNN after construction
        self.W: np.ndarray = np.zeros((n_inputs, n_units))
        self.b: np.ndarray = np.zeros((1, n_units))

        self.dW: np.ndarray = np.zeros_like(self.W)
        self.db: np.ndarray = np.zeros_like(self.b)

        self._input: Optional[np.ndarray] = None
        self._z: Optional[np.ndarray] = None       # linear output (pre-norm)
        self._z_act: Optional[np.ndarray] = None   # input to activation (post-norm)

        self.norm: Optional[RMSNorm] = RMSNorm(n_units) if use_norm else None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        self._z = x @ self.W + self.b
        self._z_act = self.norm.forward(self._z) if self.norm else self._z
        return self.activation_fn(self._z_act)

    def backward(self, delta: np.ndarray) -> np.ndarray:
        if self.activation_name == 'softmax':
            # jacobian : (batch, N, N)  where J[b,i,j] = s_i*(d_ij - s_j)
            jacobian = self.activation_fn(self._z_act, derivative=True)
            # delta_z[b,j] = sum_i delta[b,i] * J[b,i,j]
            delta_z = np.einsum('bi,bij->bj', delta, jacobian)
        else:
            delta_z = delta * self.activation_fn(self._z_act, derivative=True)

        # pass gradient back through RMSNorm if present
        if self.norm:
            delta_z = self.norm.backward(delta_z)

        self.dW = self._input.T @ delta_z
        self.db = np.sum(delta_z, axis=0, keepdims=True)
        return delta_z @ self.W.T

    def zero_grad(self) -> None:
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        if self.norm:
            self.norm.zero_grad()

    def __repr__(self) -> str:
        norm_str = '+RMSNorm' if self.norm else ''
        return (f"Layer(n_inputs={self.n_inputs}, n_units={self.n_units}, "
                f"activation='{self.activation_name}'{norm_str})")
