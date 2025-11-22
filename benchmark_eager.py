import torch
import time
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import MoleculeNet
# Import the class from your training script
from train_baseline import Tox21GCN 

# Setup
device = torch.device('cuda')

print("Loading Tox21 from MoleculeNet for benchmarking...")
dataset = MoleculeNet(root='data/Tox21_MoleculeNet', name='Tox21')

# Use a large batch size to saturate the GPU during inference
loader = DataLoader(dataset, batch_size=8192, shuffle=False) 

# Load Model
model = Tox21GCN(dataset.num_node_features, dataset.num_classes).to(device)
model.load_state_dict(torch.load('model.pth'))
model.eval()

print(f"Starting PyTorch Baseline Benchmark on {device}...")

# Warmup (get the GPU clocks up and caches filled)
print("Warming up...")
with torch.no_grad():
    for _ in range(10):
        for data in loader:
            data = data.to(device)
            _ = model(data.x.float(), data.edge_index, data.batch)

# Timing
start_time = time.time()
total_molecules = 0

print("Benchmarking...")
with torch.no_grad():
    for data in loader:
        data = data.to(device)
        _ = model(data.x.float(), data.edge_index, data.batch)
        total_molecules += data.num_graphs

end_time = time.time()
duration = end_time - start_time
throughput = total_molecules / duration

print(f"--- Baseline Results ---")
print(f"Total Molecules: {total_molecules}")
print(f"Time: {duration:.4f} seconds")
print(f"Throughput: {throughput:.2f} mols/sec")