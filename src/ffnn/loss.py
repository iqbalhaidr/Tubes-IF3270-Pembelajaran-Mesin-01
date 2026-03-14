import numpy as np

def mse(y_true: np.ndarray, y_pred: np.ndarray, derivative=False) -> np.ndarray:
  n = y_true.shape[0]
  if derivative:
      return (2 / n) * (y_pred - y_true)
  return np.mean(np.power(y_true - y_pred, 2))

def bce(y_true: np.ndarray, y_pred: np.ndarray, derivative=False) -> np.ndarray:
  n = y_true.shape[0]
  epsilon = 1e-8
  y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
  
  if derivative:
      return (1 / n) * ((y_pred_clipped - y_true) / (y_pred_clipped * (1 - y_pred_clipped)))

  loss = -(y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped))
  return np.mean(loss)

def cce(y_true: np.ndarray, y_pred: np.ndarray, derivative=False) -> np.ndarray:
  n = y_true.shape[0]
  epsilon = 1e-8
  y_pred_clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)
  
  if derivative:
      return -(1 / n) * (y_true / y_pred_clipped)

  loss = -np.sum(y_true * np.log(y_pred_clipped)) / n
  return loss