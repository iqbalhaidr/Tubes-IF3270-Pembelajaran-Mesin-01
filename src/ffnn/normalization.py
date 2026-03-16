import numpy as np


class RMSNorm:
    def __init__(self, n_features: int, eps: float = 1e-8):
        self.n_features = n_features
        self.eps = eps
        self.gamma = np.ones((1, n_features))   # learnable scale, init = 1
        self.dgamma = np.zeros_like(self.gamma)

        self._x_norm: np.ndarray = None   # cache: x / RMS(x)
        self._rms: np.ndarray = None      # cache: RMS(x), shape (batch, 1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + self.eps)
        x_norm = x / rms
        self._x_norm = x_norm
        self._rms = rms
        return self.gamma * x_norm

    def backward(self, delta: np.ndarray) -> np.ndarray:
        self.dgamma = np.sum(delta * self._x_norm, axis=0, keepdims=True)

        d_x_norm = delta * self.gamma
        dx = (1.0 / self._rms) * (
            d_x_norm
            - self._x_norm * np.mean(d_x_norm * self._x_norm, axis=1, keepdims=True)
        )
        return dx

    def zero_grad(self) -> None:
        self.dgamma = np.zeros_like(self.gamma)

    def update(self, learning_rate: float) -> None:
        self.gamma -= learning_rate * self.dgamma
