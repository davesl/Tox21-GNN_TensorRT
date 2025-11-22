import torch
import torch_tensorrt # Registers the "tensorrt" backend for torch.compile
import time
import numpy as np
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader

# --- SETUP ---
device = torch.device('cuda')
BATCH_SIZE = 1024 

print(f"Setting up Hybrid TensorRT Benchmark on {device}...")

# --- RE-DEFINE MODEL ---
class Tox21GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(Tox21GCN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, 64)
        self.lin = torch.nn.Linear(64, num_classes)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.conv3(x, edge_index)
        # The "Graph Break" happens here automatically!
        x = global_mean_pool(x, batch)
        x = self.lin(x)
        return x

# --- LOAD DATA ---
print("Loading Data...")
dataset = MoleculeNet(root='data/Tox21_MoleculeNet', name='Tox21')
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

model = Tox21GCN(dataset.num_node_features, dataset.num_classes).to(device)
try:
    model.load_state_dict(torch.load('model.pth'))
    print("Loaded trained weights.")
except:
    print("Warning: No weights found (using random init for speed test)")

model.eval()

# Warmup Input
for batch in loader:
    batch = batch.to(device)
    example_x = batch.x.float()
    example_edge_index = batch.edge_index.long()
    example_batch = batch.batch.long()
    break

# --- THE COMPILER ---
print("\n[Step 1] Compiling with Backend='tensorrt'...")
print("This allows TensorRT to optimize the kernels while Dynamo handles the dynamic shapes.")

start_compile = time.time()

# This is the magic line. 
# dynamic=True tells it to handle varying batch sizes.
optimized_model = torch.compile(
    model, 
    backend="tensorrt", 
    dynamic=True,
    options={
        "enabled_precisions": {torch.float, torch.half}, # FP16
        "truncate_long_and_double": True
    }
)

# Trigger JIT (First Run is slow)
with torch.no_grad():
    try:
        _ = optimized_model(example_x, example_edge_index, example_batch)
        print(f"Compilation finished in {time.time() - start_compile:.2f}s")
    except Exception as e:
        print(f"\nTensorRT Backend Warning: {e}")
        print("Falling back to 'inductor' (NVIDIA Triton) backend...")
        optimized_model = torch.compile(model, backend="inductor", mode="reduce-overhead")
        _ = optimized_model(example_x, example_edge_index, example_batch)

# --- BENCHMARK ---
print("\n[Step 2] Benchmarking...")
start_time = time.time()
iterations = 500 

with torch.no_grad():
    for _ in range(iterations):
        _ = optimized_model(example_x, example_edge_index, example_batch)

end_time = time.time()
total_molecules = BATCH_SIZE * iterations
throughput = total_molecules / (end_time - start_time)

print(f"\n=== FINAL OPTIMIZED RESULTS ===")
print(f"Throughput: {throughput:.2f} mols/sec")