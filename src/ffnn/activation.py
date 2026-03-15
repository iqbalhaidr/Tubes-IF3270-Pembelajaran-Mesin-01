import numpy as np

def linear(x: np.ndarray, derivative=False) -> np.ndarray:
  if derivative:
    return np.ones_like(x)
  return x

def ReLU(x: np.ndarray, derivative=False) -> np.ndarray:
  if derivative:
    return np.where(x > 0, 1, 0)
  return np.maximum(0, x)

def sigmoid(x: np.ndarray, derivative=False) -> np.ndarray:
  x_clipped = np.clip(x, -500, 500)
  s = 1 / (1 + np.exp(-x_clipped))
  if derivative:
    return s * (1 - s)
  return s

def tanh(x: np.ndarray, derivative=False) -> np.ndarray:
  t = np.tanh(x)
  if derivative:
    return 1 - (t ** 2)
  return t

def softmax(x: np.ndarray, derivative=False) -> np.ndarray:
  shifted_x = x - np.max(x, axis=1, keepdims=True)
  s = np.exp(shifted_x) / np.sum(np.exp(shifted_x), axis=1, keepdims=True)

  if derivative:
    B, N = s.shape
    jacobian = np.zeros((B, N, N))
    jacobian[:, np.arange(N), np.arange(N)] = s
    jacobian -= s[:, :, np.newaxis] * s[:, np.newaxis, :]
    return jacobian

  return s

def leaky_relu(x: np.ndarray, derivative=False) -> np.ndarray:
  alpha = 0.01 
  if derivative:
    return np.where(x > 0, 1.0, alpha)
  return np.where(x > 0, x, alpha * x)

def elu(x: np.ndarray, derivative=False) -> np.ndarray:
  alpha = 1.0
  if derivative:
    return np.where(x > 0, 1.0, alpha * np.exp(x))
  return np.where(x > 0, x, alpha * (np.exp(x) - 1.0))