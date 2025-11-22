# Project: Accelerated GNN Inference for Drug Discovery (Tox21)

**Author:** David Slater
**Tech Stack:** PyTorch 2.0, NVIDIA TensorRT, PyTorch Geometric, CUDA

## 🎯 Project Goal
To demonstrate a production-grade optimization workflow for Graph Neural Networks (GNNs) in drug discovery. This project benchmarks the inference speed of a GCN model on the Tox21 dataset, accelerating it using **NVIDIA TensorRT** and **PyTorch 2.0 Compile** on the NVIDIA Blackwell architecture (RTX 5090).

## 🚀 Benchmark Results

| Configuration | Batch Size | Throughput (mols/sec) | Speed-Up |
| :--- | :--- | :--- | :--- |
| **PyTorch (Eager Mode)** | 1024 | 28,269 | 1.0x (Baseline) |
| **PyTorch 2.0 + TensorRT (Graph Mode)** | 1024 | **96,785** | **3.4x** |

> **Key Learning:** Standard TensorRT compilation often fails on GNNs due to data-dependent shapes (variable atoms/bonds). I solved this by using `torch.compile(backend="tensorrt", dynamic=True)`, which allows PyTorch to handle dynamic graph sparsity while offloading heavy compute kernels to TensorRT.

## 💡 Technical Architecture
- **Model:** 3-Layer GCN (PyTorch Geometric)
- **Dataset:** Tox21 (MoleculeNet)
- **Hardware:** NVIDIA GeForce RTX 5090 (WSL2 / Ubuntu 24.04)
- **Optimization Strategy:**
    - **Problem:** Dynamic input shapes (variable atoms/bonds) prevented static TRT engine building.
    - **Solution:** Implemented `torch.compile(backend="tensorrt", dynamic=True)`.
    - **Result:** This Hybrid approach allowed Dynamo to handle dynamic sparsity (scatter ops) while offloading compute-heavy kernels to TensorRT, achieving a **3.4x** speed-up over the baseline case.

    ---

## 🛠️ Installation & Setup

This project requires a Linux environment (or WSL2 on Windows) with an NVIDIA GPU.

### 1. Prerequisites
- **OS:** Linux (Ubuntu 22.04/24.04) or Windows WSL2
- **Python:** 3.10 (Recommended for TensorRT stability)
- **CUDA:** 12.x

### 2. Set up the Environment
It is recommended to use a virtual environment to avoid linker conflicts.

```bash
# Create and activate venv
python3.10 -m venv trt_env
source trt_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Reproduce the Benchmark

**Step 1: Train the Model**
Trains a GCN on the Tox21 dataset (MoleculeNet) for 200 epochs to generate weights.
```bash
python train.py
```

Output: Saves trained weights to model.pth.

**Step 2: Run the Baseline (Eager Mode) Benchmark**
Benchmarks standard PyTorch performance (no compilation).

```bash
python benchmark_eager.py
```

Output: ~28,000 mols/sec (on RTX 5090)

**Step 3: Run the Optimization (Compiled Mode) Benchmark**
Benchmarks the torch.compile pipeline with TensorRT backend.

```bash
python benchmark_compile.py
```

Output: ~96,000 mols/sec (3.4x Speed-up on RTX 5090)

### 4. Repository Structure

- train.py: Training script using PyTorch Geometric and MoleculeNet.
- benchmark_eager.py: Baseline script using PyTorch eager mode.
- benchmark_compile.py: Optimization script using torch.compile(backend="tensorrt").
- model.pth: Saved model weights (generated after training).

## 🐳 Deployment (Docker / NIM-Ready)

To solve environment reproducibility issues (like `LD_LIBRARY_PATH` conflicts), this project is containerized using the official **NVIDIA PyTorch NGC** base image.

### Build & Run
```bash
# Build the container
docker build -t tox21-gnn-optimization .

# Run the full benchmark inside the container
# --gpus all passes the RTX 5090 through to Docker
docker run --gpus all --rm tox21-gnn-optimization