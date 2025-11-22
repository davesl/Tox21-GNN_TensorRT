# Start with the NVIDIA "Gold Standard" PyTorch image
# This aligns with the NIM philosophy of using optimized base layers
FROM nvcr.io/nvidia/pytorch:24.01-py3

# Set working directory
WORKDIR /app

# Install Python dependencies
# We only need the GNN specifics because PyTorch/CUDA are already in the image
RUN pip install --no-cache-dir \
    torch_geometric \
    pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cu124.html \
    rdkit \
    tensorrt

# Copy the project files
COPY requirements.txt .
COPY train.py .
COPY benchmark_eager.py .
COPY benchmark_compile.py .

# Default command: Run the full pipeline
# 1. Train the model
# 2. Run the Baseline
# 3. Run the Optimization
CMD python train.py && echo "\n--- RUNNING BASELINE ---" && python benchmark_eager.py && echo "\n--- RUNNING OPTIMIZATION ---" && python benchmark_compile.py