<h1 align="center"> Tugas Besar 1 IF3270 Pembelajaran Mesin </h1>
<h1 align="center"> Feedforward Neural Network (FFNN) </h1>

## Table of Contents
1. [Deskripsi Singkat](#deskripsi-singkat)
2. [Fitur](#fitur)
3. [Requirements](#requirements)
4. [How to Run](#how-to-run)
5. [Project Structure](#project-structure)
6. [Kontributor](#kontributor)

## Deskripsi Singkat
Proyek ini merupakan implementasi *Feedforward Neural Network* (FFNN) yang dibangun sepenuhnya dari awal (*from scratch*) menggunakan bahasa pemrograman Python dan pustaka NumPy. Modul ini mencakup fungsionalitas utama seperti *forward propagation*, *backward propagation*, pembaruan bobot (*weight update*) berbasis *Gradient Descent*, serta penyimpanan/pemuatan model.

Selain fungsionalitas wajib, repositori ini juga menyediakan analisis eksperimental mendalam pada dataset `global_student_placement_and_salary.csv`. Eksperimen mencakup variasi arsitektur (*depth* dan *width*), fungsi aktivasi, *learning rate*, inisialisasi bobot, hingga perbandingan metrik kinerja dengan `MLPClassifier` dari *library* Scikit-Learn.

## Fitur
Berikut adalah fungsionalitas dan fitur yang tersedia di dalam modul FFNN ini:
| NO  | Fitur                     | Deskripsi                                                                                             |
|:---:|-----------------------------|-------------------------------------------------------------------------------------------------------|
|  1  | Core FFNN                   | Implementasi *forward* dan *backward propagation* untuk *batch input*.                                |
|  2  | Activation Functions        | Mendukung Linear, Sigmoid, Tanh, ReLU, Softmax, serta tambahan **Leaky ReLU** dan **ELU**.            | 
|  3  | Loss Functions              | Mendukung perhitungan *Mean Squared Error* (MSE), Binary Cross-Entropy, dan Categorical Cross-Entropy.| 
|  4  | Weight Initialization       | Mendukung metode inisialisasi Zero, Uniform, Normal, serta tambahan **Xavier** dan **He**.            |
|  5  | Regularization              | Dilengkapi dengan penalti regulerisasi L1 dan L2 pada saat *weight update*.                           |
|  6  | **[BONUS]** Autodiff Engine | Mesin komputasi graf berbasis tensor untuk mencari gradien/turunan secara otomatis tanpa kalkulus manual.|
|  7  | **[BONUS]** RMSNorm         | Implementasi *Root Mean Square Normalization* pada *layer* untuk stabilisasi *forward propagation*.   |
|  8  | **[BONUS]** Adam Optimizer  | Algoritma optimasi *Adaptive Moment Estimation* sebagai alternatif dari standard SGD.                 |

## Requirements
| NO | Required Library / Tool | Reference Link                                                                                         |
|:--:|-------------------------|--------------------------------------------------------------------------------------------------------|
|  1 | Python 3.x              | [Python Download](https://www.python.org/downloads/)                                                   | 
|  2 | NumPy                   | [NumPy Documentation](https://numpy.org/)                                                              |
|  3 | Matplotlib              | [Matplotlib Documentation](https://matplotlib.org/)                                                    |
|  4 | Scikit-Learn            | [Scikit-Learn Documentation](https://scikit-learn.org/stable/)                                         |
|  5 | Jupyter Notebook        | [Jupyter](https://jupyter.org/)                                                                        |

## How to Run 
### 1. Clone Repository
Buka terminal/CMD Anda, lalu jalankan perintah berikut untuk mengunduh repositori:
```bash
git clone https://github.com/Ferdin-Arsenic/Tubes1_IF3270_Mau-Lebaran.git
cd Tubes1_IF3270_Mau-Lebaran
```
### 2. Install Dependencies
```bash
pip install numpy matplotlib pandas scikit-learn jupyter
```
### 3. Run Experiments
Seluruh eksperimen dan analisis model dilakukan di dalam _notebook_. Untuk menjalankannya:
```bash
cd src
jupyter notebook notebook.ipynb
```
atau klik `Run All` untuk menjalankan seluruh _cell_.
## Project Structure
```plaintext
.
├── dataset/
│   └── datasetml_2026.csv
├── src/
│   ├── ffnn/
│   │   ├── __init__.py
│   │   ├── activation.py       # Kumpulan fungsi aktivasi
│   │   ├── loss.py             # Kumpulan fungsi loss
│   │   ├── initializer.py      # Kumpulan fungsi inisialisasi bobot
│   │   ├── layer.py            # Abstraksi layer FFNN
│   │   ├── ffnn.py             # Kelas arsitektur utama model FFNN
│   │   ├── optimizer.py        # Adam Optimizer
│   │   ├── normalization.py    # RMSNorm 
│   │   ├── autodiff.py         # Kelas Tensor untuk graf komputasi
│   │   └── autodiff_ffnn.py    # Varian FFNN dengan Autodiff
│   └── notebook.ipynb
├── doc/
│   └── Laporan - Kel. 41 Mau Lebaran.pdf
└── README.md
```

## Kontributor
### **Kelompok 41 - Mau Lebaran**
|   NIM    |                  Nama                  | Pembagian Tugas |
| :------: |  ------------------------------------  |  -------------  |
| 13523096 |       Muhammad Edo Raduputu Aprima     | Implementasi Automatic Differentiation (Autodiff), Autodiff FFNN Layer, Notebook, dan Laporan. |
| 13523111 |          Muhammad Iqbal Haidar         | Implementasi Fungsi Aktivasi, Fungsi Loss, Inisialisasi Bobot, RMSNorm, dan Laporan. |
| 13523117 |         Ferdin Arsenarendra P.         | Implementasi Forward & Backward Propagation (FFNN Base Layer), Adam Optimizer, dan Laporan. |
