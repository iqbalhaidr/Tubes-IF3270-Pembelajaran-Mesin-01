import numpy as np
from typing import List
from .layer import Layer


class Adam:
    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._state: dict = {}   # per-layer moment estimates

    def _init_state(self, layers: List[Layer]) -> None:
        for i, layer in enumerate(layers):
            if i not in self._state:
                self._state[i] = {
                    'mW': np.zeros_like(layer.W),
                    'vW': np.zeros_like(layer.W),
                    'mb': np.zeros_like(layer.b),
                    'vb': np.zeros_like(layer.b),
                }

    def update(self, layers: List[Layer]) -> None:
        self._init_state(layers)
        self.t += 1
        bc1 = 1 - self.beta1 ** self.t   # bias correction 1
        bc2 = 1 - self.beta2 ** self.t   # bias correction 2

        for i, layer in enumerate(layers):
            s = self._state[i]

            # weights
            s['mW'] = self.beta1 * s['mW'] + (1 - self.beta1) * layer.dW
            s['vW'] = self.beta2 * s['vW'] + (1 - self.beta2) * layer.dW ** 2
            m_hat = s['mW'] / bc1
            v_hat = s['vW'] / bc2
            layer.W -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            # biases
            s['mb'] = self.beta1 * s['mb'] + (1 - self.beta1) * layer.db
            s['vb'] = self.beta2 * s['vb'] + (1 - self.beta2) * layer.db ** 2
            m_hat_b = s['mb'] / bc1
            v_hat_b = s['vb'] / bc2
            layer.b -= self.lr * m_hat_b / (np.sqrt(v_hat_b) + self.eps)

            if layer.norm:
                layer.norm.update(self.lr)

    def reset(self) -> None:
        self.t = 0
        self._state = {}
