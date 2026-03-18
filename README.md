# Tugas Besar 1 IF3270 Pembelajaran Mesin 2025/2026 — Feedforward Neural Network

Tugas Besar 1 IF3270 Pembelajaran Mesin 2025/2026
Implementasi **Feedforward Neural Network (FFNN) from scratch** menggunakan NumPy.

## Struktur Repository

```
.
├── src/
│   ├── ffnn/
│   │   ├── __init__.py
│   │   ├── activation.py       — Linear, ReLU, Sigmoid, Tanh, Softmax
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

## Penggunaan
1. Clone repositori ini ke perangkat lokal
2. Instalasi Dependencies
```bash
pip install numpy matplotlib pandas scikit-learn jupyter
```
3. Run
```bash
cd src
jupyter notebook notebook.ipynb
```

## Pembagian Tugas
Kelompok 41 - Mau Lebaran
| NIM | Nama | Tugas |
|-----|------|-------|
| 13523096 | Muhammad Edo Raduputu Aprima | Notebook (testing), Automatic Differentiation |
| 13523111 | Muhammad Iqbal Haidar | Fungsi aktivasi (include Leaky ReLU dan ELU ), Fungsi loss, Inisialisasi bobot (include Xavier dan He initialization)  |
| 13523117 | Ferdin Arsenarendra P | Penerapan forward propagation, backward propagation, weight update, RMS normalization , Optimizer Adam, |
