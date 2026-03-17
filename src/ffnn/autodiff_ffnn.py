import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict

from .autodiff import Tensor
from . import initializer as init_module

TENSOR_ACTIVATIONS = {
    "linear": lambda x: x,
    "relu": lambda x: x.relu(),
    "sigmoid": lambda x: x.sigmoid(),
    "tanh": lambda x: x.tanh(),
    "softmax": lambda x: x.softmax(),
    "leaky_relu": lambda x: x.leaky_relu(),
    "elu": lambda x: x.elu(),
}

def apply_tensor_activation(name: str, x: Tensor) -> Tensor:
    func = TENSOR_ACTIVATIONS.get(name.lower())
    if not func:
        raise ValueError(f"Activation '{name}' is not supported in Autodiff FFNN.")
    return func(x)

def get_team_initialized_weights(n_inputs: int, n_units: int, init_type: str, **kwargs) -> np.ndarray:
    init_type = init_type.lower()
    
    if init_type == 'zeros':
        return init_module.init_zeros(n_inputs, n_units)
    elif init_type == 'normal':
        return init_module.init_normal(n_inputs, n_units, **kwargs)
    elif init_type == 'xavier':
        return init_module.init_xavier(n_inputs, n_units, **kwargs)
    elif init_type == 'he':
        return init_module.init_he(n_inputs, n_units, **kwargs)
    else: 
        lower = kwargs.get('lower_bound', -0.1)
        upper = kwargs.get('upper_bound', 0.1)
        seed = kwargs.get('seed', None)
        return init_module.init_uniform(n_inputs, n_units, lower_bound=lower, upper_bound=upper, seed=seed)

class AutodiffLayer:
    def __init__(self, n_inputs: int, n_units: int, activation: str, weight_init: str, **init_kwargs):
        self.n_inputs = n_inputs
        self.n_units = n_units
        self.activation_name = activation.lower()

        w_raw = get_team_initialized_weights(n_inputs, n_units, weight_init, **init_kwargs)
        b_raw = np.zeros((1, n_units))

        self.W = Tensor(w_raw, track_grad=True, label="Weight")
        self.b = Tensor(b_raw, track_grad=True, label="Bias")

    def forward(self, x: Tensor) -> Tensor:
        z = x @ self.W + self.b
        return apply_tensor_activation(self.activation_name, z)

    def reset_gradients(self) -> None:
        self.W.reset_grad()
        self.b.reset_grad()

    @property
    def w_data(self): return self.W.data
    @property
    def b_data(self): return self.b.data
    @property
    def w_grad(self): return self.W.grad
    @property
    def b_grad(self): return self.b.grad

def compute_mse_loss(y_true: np.ndarray, y_pred: Tensor) -> Tensor:
    target = Tensor(y_true, track_grad=False)
    diff = y_pred - target
    return (diff ** 2).mean()

def compute_bce_loss(y_true: np.ndarray, y_pred: Tensor) -> Tensor:
    target = Tensor(y_true, track_grad=False)
    one = Tensor(1.0, track_grad=False)
    log_preds = y_pred.log()
    log_inv_preds = (one - y_pred).log()
    loss_vals = (target * log_preds) + ((one - target) * log_inv_preds)
    return (loss_vals * Tensor(-1.0, track_grad=False)).mean()

LOSS_BUILDERS = {
    "mse": compute_mse_loss,
    "binary_crossentropy": compute_bce_loss,
}

class AutodiffFFNN:
    def __init__(
        self, layer_sizes: List[int], activations: List[str], 
        loss: str = "mse", weight_initializer: str = "uniform",
        regularization: Optional[str] = None, lambda_reg: float = 0.0,
        learning_rate: float = 0.01, **init_kwargs
    ):
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Number of activations must match number of hidden layers.")

        self.layer_sizes = layer_sizes
        self.activations = activations
        self.loss_name = loss.lower()
        self.regularization = regularization.lower() if regularization else None
        self.lambda_reg = lambda_reg
        self.learning_rate = learning_rate

        self.layers = [
            AutodiffLayer(layer_sizes[i], layer_sizes[i + 1], activations[i], weight_initializer, **init_kwargs)
            for i in range(len(layer_sizes) - 1)
        ]

    def forward(self, X: np.ndarray) -> Tensor:
        node = Tensor(X, track_grad=False, label="Input_X")
        for layer in self.layers:
            node = layer.forward(node)
        return node

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X).data

    def fit(self, X_train, y_train, X_val=None, y_val=None, batch_size=32, learning_rate=None, epochs=100, verbose=1) -> Dict[str, List[float]]:
        if learning_rate is not None:
            self.learning_rate = learning_rate
        
        build_loss_graph = LOSS_BUILDERS.get(self.loss_name)
        if not build_loss_graph:
            raise ValueError(f"Loss '{self.loss_name}' not mapped in AutodiffFFNN.")

        n_samples = X_train.shape[0]
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            indices = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X_train[indices], y_train[indices]
            
            epoch_loss = 0.0
            n_batches = 0

            for start_idx in range(0, n_samples, batch_size):
                X_batch = X_shuffled[start_idx : start_idx + batch_size]
                y_batch = y_shuffled[start_idx : start_idx + batch_size]

                for layer in self.layers:
                    layer.reset_gradients()

                preds_tensor = self.forward(X_batch)
                loss_tensor = build_loss_graph(y_batch, preds_tensor)
                epoch_loss += float(loss_tensor.data)
                n_batches += 1

                loss_tensor.backward()
                self._apply_sgd_step()

            history["train_loss"].append(epoch_loss / n_batches)

            val_str = ""
            if X_val is not None and y_val is not None:
                val_preds_tensor = Tensor(self.predict(X_val), track_grad=False)
                v_loss_tensor = build_loss_graph(y_val, val_preds_tensor)
                v_loss = float(v_loss_tensor.data)
                
                history["val_loss"].append(v_loss)
                val_str = f" | val_loss: {v_loss:.4f}"

            if verbose:
                print(f"\rEpoch {epoch:>3}/{epochs} - train_loss: {history['train_loss'][-1]:.4f}{val_str}", end="")

        if verbose: print()
        return history

    def _apply_sgd_step(self):
        lr = self.learning_rate
        for layer in self.layers:
            g_W, g_b = layer.w_grad, layer.b_grad
            
            if self.regularization == "l1":
                g_W += self.lambda_reg * np.sign(layer.w_data)
            elif self.regularization == "l2":
                g_W += 2.0 * self.lambda_reg * layer.w_data

            layer.W.data -= lr * g_W
            layer.b.data -= lr * g_b

    # Utilities & Plots 
    def plot_weight_distribution(self, layer_indices: Optional[List[int]] = None) -> None:
        indices = layer_indices if layer_indices is not None else list(range(len(self.layers)))
        n = len(indices)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1: axes = [axes]
        
        for ax, idx in zip(axes, indices):
            layer = self.layers[idx]
            ax.hist(layer.w_data.flatten(), bins=50, color="steelblue", edgecolor="white", alpha=0.85)
            ax.set_title(f"[Autodiff] Layer {idx} Weights\n{layer.activation_name}")
            ax.set_xlabel("Weight value")
            ax.set_ylabel("Count")
            
        plt.tight_layout()
        plt.show()

    def plot_gradient_distribution(self, layer_indices: Optional[List[int]] = None) -> None:
        indices = layer_indices if layer_indices is not None else list(range(len(self.layers)))
        n = len(indices)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        if n == 1: axes = [axes]
            
        for ax, idx in zip(axes, indices):
            layer = self.layers[idx]
            ax.hist(layer.w_grad.flatten(), bins=50, color="tomato", edgecolor="white", alpha=0.85)
            ax.set_title(f"[Autodiff] Layer {idx} Gradients\n{layer.activation_name}")
            ax.set_xlabel("Gradient value")
            ax.set_ylabel("Count")
            
        plt.tight_layout()
        plt.show()

    def summary(self) -> None:
        print("=" * 60)
        print(f"{'AutodiffFFNN Summary':^60}")
        print("=" * 60)
        total_params = 0
        for i, layer in enumerate(self.layers):
            n_params = layer.w_data.size + layer.b_data.size
            total_params += n_params
            print(f"  Layer {i:>2}: {layer.n_inputs:>4} -> {layer.n_units:>4}  |  {layer.activation_name}  |  params: {n_params}")
        print("-" * 60)
        print(f"  Loss          : {self.loss_name}")
        print(f"  Optimizer     : SGD  lr={self.learning_rate}")
        print(f"  Regularization: {self.regularization}  lambda={self.lambda_reg}")
        print(f"  Total params  : {total_params}")
        print("=" * 60)