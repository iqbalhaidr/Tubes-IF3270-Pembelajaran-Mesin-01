import numpy as np

def init_zero(input_size: int, output_size: int) -> np.ndarray:
  return np.zeros((input_size, output_size))

def init_uniform(input_size: int, output_size: int, lower_bound: float = -0.05, upper_bound: float = 0.05, seed: int = None) -> np.ndarray:
  if seed is not None:
      np.random.seed(seed)
  return np.random.uniform(low=lower_bound, high=upper_bound, size=(input_size, output_size))

def init_normal(input_size: int, output_size: int, mean: float = 0.0, variance: float = 0.01, seed: int = None) -> np.ndarray:
  if seed is not None:
      np.random.seed(seed)
  std_dev = np.sqrt(variance)
  return np.random.normal(loc=mean, scale=std_dev, size=(input_size, output_size))

def init_xavier(input_size: int, output_size: int, seed: int = None) -> np.ndarray:
  if seed is not None:
      np.random.seed(seed)
  # Xavier Uniform
  limit = np.sqrt(6.0 / (input_size + output_size))
  return np.random.uniform(low=-limit, high=limit, size=(input_size, output_size))

def init_he(input_size: int, output_size: int, seed: int = None) -> np.ndarray:
  if seed is not None:
      np.random.seed(seed)
  std_dev = np.sqrt(2.0 / input_size)
  return np.random.normal(loc=0.0, scale=std_dev, size=(input_size, output_size))