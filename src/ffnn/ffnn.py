import json
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict

from .layer import Layer
from . import loss as loss_module
from . import initializer as init_module


LOSS_MAP = {
    'mse': loss_module.mse,
    'bce': loss_module.bce,
    'binary_crossentropy': loss_module.bce,
    'cce': loss_module.cce,
    'categorical_crossentropy': loss_module.cce,
}

INIT_MAP = {
    'zero': init_module.init_zero,
    'zeros': init_module.init_zero,
    'uniform': init_module.init_uniform,
    'normal': init_module.init_normal,
    'xavier': init_module.init_xavier,
    'he': init_module.init_he,
}


class FFNN:
    def __init__(
        self,
        layer_sizes: List[int],
        activations: List[str],
        loss: str = 'bce',
        weight_initializer: str = 'uniform',
        regularization: Optional[str] = None,
        lambda_reg: float = 0.0,
        use_norm: bool = False,
        **init_kwargs,
    ):
        assert len(activations) == len(layer_sizes) - 1, (
            "len(activations) must equal len(layer_sizes) - 1"
        )

        loss_key = loss.lower()
        if loss_key not in LOSS_MAP:
            raise ValueError(f"Unknown loss '{loss}'. Available: {list(LOSS_MAP.keys())}")
        self.loss_fn = LOSS_MAP[loss_key]
        self.loss_name = loss_key

        init_key = weight_initializer.lower()
        if init_key not in INIT_MAP:
            raise ValueError(f"Unknown initializer '{weight_initializer}'. Available: {list(INIT_MAP.keys())}")
        self._init_fn = INIT_MAP[init_key]
        self._init_kwargs = init_kwargs
        self.weight_initializer_name = init_key

        self.regularization = regularization.lower() if regularization else None
        self.lambda_reg = lambda_reg
        self.use_norm = use_norm

        self.layer_sizes = layer_sizes
        self.activations = activations

        # Build layers and initialise weights
        self.layers: List[Layer] = []
        for i in range(len(layer_sizes) - 1):
            layer = Layer(layer_sizes[i], layer_sizes[i + 1], activations[i], use_norm=use_norm)
            layer.W = self._init_fn(layer_sizes[i], layer_sizes[i + 1], **init_kwargs)
            layer.b = np.zeros((1, layer_sizes[i + 1]))
            self.layers.append(layer)

    # Forward
    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    # Backward
    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        delta = self.loss_fn(y_true, y_pred, derivative=True)
        for layer in reversed(self.layers):
            delta = layer.backward(delta)

    # Weight update
    def _reg_gradient(self, W: np.ndarray) -> np.ndarray:
        if self.regularization == 'l1':
            return self.lambda_reg * np.sign(W)
        if self.regularization == 'l2':
            return 2 * self.lambda_reg * W
        return 0.0

    def update_weights(self, learning_rate: float, optimizer=None) -> None:
        if optimizer is not None:
            # apply regularization gradient before optimizer step
            for layer in self.layers:
                layer.dW += self._reg_gradient(layer.W)
            optimizer.update(self.layers)
        else:
            for layer in self.layers:
                layer.W -= learning_rate * (layer.dW + self._reg_gradient(layer.W))
                layer.b -= learning_rate * layer.db
                if layer.norm:
                    layer.norm.update(learning_rate)

    # Training
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        epochs: int = 100,
        verbose: int = 1,
        optimizer=None,
    ) -> Dict[str, List[float]]:

        history: Dict[str, List[float]] = {'train_loss': [], 'val_loss': []}
        n = X_train.shape[0]

        for epoch in range(1, epochs + 1):
            # Shuffle
            idx = np.random.permutation(n)
            X_shuf, y_shuf = X_train[idx], y_train[idx]

            # Mini-batch loop
            for start in range(0, n, batch_size):
                X_batch = X_shuf[start:start + batch_size]
                y_batch = y_shuf[start:start + batch_size]

                for layer in self.layers:
                    layer.zero_grad()

                y_pred = self.forward(X_batch)
                self.backward(y_batch, y_pred)
                self.update_weights(learning_rate, optimizer)

            # Epoch metrics
            train_loss = float(self.loss_fn(y_train, self.forward(X_train)))
            history['train_loss'].append(train_loss)

            val_loss_str = ''
            if X_val is not None and y_val is not None:
                val_loss = float(self.loss_fn(y_val, self.forward(X_val)))
                history['val_loss'].append(val_loss)
                val_loss_str = f'  val_loss: {val_loss:.6f}'

            if verbose:
                bar_len = 30
                filled = int(bar_len * epoch / epochs)
                bar = '=' * filled + '-' * (bar_len - filled)
                print(f'\rEpoch {epoch:>4}/{epochs} [{bar}]'
                      f'  train_loss: {train_loss:.6f}{val_loss_str}',
                      end='', flush=True)

        if verbose:
            print()

        return history

    # Plots
    def plot_weight_distribution(self, layer_indices: Optional[List[int]] = None) -> None:
        indices = layer_indices if layer_indices is not None else range(len(self.layers))
        n_plots = len(list(indices))
        _, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
        if n_plots == 1:
            axes = [axes]
        for ax, i in zip(axes, indices):
            ax.hist(self.layers[i].W.flatten(), bins=50, color='steelblue', edgecolor='none')
            ax.set_title(f'Layer {i} — Weight Distribution')
            ax.set_xlabel('Weight value')
            ax.set_ylabel('Count')
        plt.tight_layout()
        plt.show()

    def plot_gradient_distribution(self, layer_indices: Optional[List[int]] = None) -> None:
        indices = layer_indices if layer_indices is not None else range(len(self.layers))
        n_plots = len(list(indices))
        _, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
        if n_plots == 1:
            axes = [axes]
        for ax, i in zip(axes, indices):
            ax.hist(self.layers[i].dW.flatten(), bins=50, color='darkorange', edgecolor='none')
            ax.set_title(f'Layer {i} — Gradient Distribution')
            ax.set_xlabel('Gradient value')
            ax.set_ylabel('Count')
        plt.tight_layout()
        plt.show()

    # Save / Load
    def save(self, filepath: str) -> None:
        data = {
            'layer_sizes': self.layer_sizes,
            'activations': self.activations,
            'loss': self.loss_name,
            'weight_initializer': self.weight_initializer_name,
            'regularization': self.regularization,
            'lambda_reg': self.lambda_reg,
            'use_norm': self.use_norm,
            'layers': [
                {
                    'W': layer.W.tolist(),
                    'b': layer.b.tolist(),
                    'gamma': layer.norm.gamma.tolist() if layer.norm else None,
                }
                for layer in self.layers
            ],
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)

    @classmethod
    def load(cls, filepath: str) -> 'FFNN':
        with open(filepath, 'r') as f:
            data = json.load(f)

        model = cls(
            layer_sizes=data['layer_sizes'],
            activations=data['activations'],
            loss=data['loss'],
            weight_initializer=data['weight_initializer'],
            regularization=data['regularization'],
            lambda_reg=data['lambda_reg'],
            use_norm=data.get('use_norm', False),
        )
        for layer, saved in zip(model.layers, data['layers']):
            layer.W = np.array(saved['W'])
            layer.b = np.array(saved['b'])
            if layer.norm and saved.get('gamma') is not None:
                layer.norm.gamma = np.array(saved['gamma'])
        return model

    def summary(self) -> None:
        print('=' * 55)
        print(f"{'FFNN Summary':^55}")
        print('=' * 55)
        total = 0
        for i, layer in enumerate(self.layers):
            norm_params = layer.norm.gamma.size if layer.norm else 0
            n = layer.W.size + layer.b.size + norm_params
            total += n
            norm_str = '+RMSNorm' if layer.norm else ''
            print(f'  Layer {i:>2}: {layer.n_inputs:>4} → {layer.n_units:>4}'
                  f'  |  {layer.activation_name:<8}{norm_str}  |  params: {n}')
        print('-' * 55)
        print(f'  Loss   : {self.loss_name}')
        print(f'  Reg    : {self.regularization}  λ={self.lambda_reg}')
        print(f'  Norm   : {"RMSNorm" if self.use_norm else "None"}')
        print(f'  Total  : {total} params')
        print('=' * 55)

    def __repr__(self) -> str:
        return f'FFNN(layer_sizes={self.layer_sizes}, loss={self.loss_name})'
