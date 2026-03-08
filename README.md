# Tubes1 IF3270 — Feedforward Neural Network

Tugas Besar 1 IF3270 Pembelajaran Mesin 2025/2026
Implementasi **Feedforward Neural Network (FFNN) from scratch** menggunakan NumPy.

## Anggota Kelompok

| NIM | Nama |
|-----|------|
| ... | ... |
| ... | ... |
| ... | ... |

## Struktur Repository

```
.
├── src/
│   ├── ffnn/
│   │   ├── __init__.py
│   │   ├── activation.py       — Linear, ReLU, Sigmoid, Tanh, Softmax, LeakyReLU, ELU
│   │   ├── loss.py             — MSE, BinaryCrossEntropy, CategoricalCrossEntropy
│   │   ├── initializer.py      — Zero, Uniform, Normal, Xavier, He
│   │   ├── layer.py            — Layer (forward + backward)
│   │   ├── ffnn.py             — FFNN (train, save, load, plots)
│   │   ├── optimizer.py        — SGD, Adam  [BONUS]
│   │   ├── normalization.py    — RMSNorm    [BONUS]
│   │   ├── autodiff.py         — Tensor autograd engine  [BONUS]
│   │   └── autodiff_ffnn.py    — FFNN using autodiff     [BONUS]
│   └── notebook.ipynb
├── doc/
│   └── laporan.pdf
└── README.md
```

## Setup

```bash
pip install numpy matplotlib pandas scikit-learn jupyter
```

## Menjalankan Notebook

```bash
cd src
jupyter notebook notebook.ipynb
```

## Pembagian Tugas

| NIM | Nama | Tugas |
|-----|------|-------|
| ... | ... | ... |
| ... | ... | ... |
| ... | ... | ... |
