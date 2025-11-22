import time
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader

# --- HYPERPARAMETERS FOR RTX 5090 ---
# Old: Batch 64, Epochs 10
# New: Batch 1024, Epochs 200
TRAIN_BATCH_SIZE = 1024 
EPOCHS = 200

# 1. Load the "Customer" Dataset (MoleculeNet)
print("Loading Tox21 from MoleculeNet...")
# Note: We explicitly ask for the 'Tox21' name here.
dataset = MoleculeNet(root='data/Tox21_MoleculeNet', name='Tox21')

# 2. Define the "Customer" Model (GCN)
class Tox21GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(Tox21GCN, self).__init__()
        # Define three graph convolution layers
        self.conv1 = GCNConv(num_node_features, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, 64)
        self.lin = torch.nn.Linear(64, num_classes)

    def forward(self, x, edge_index, batch):
        # 1. Obtain node embeddings
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.conv3(x, edge_index)

        # 2. Readout layer (Pooling)
        x = global_mean_pool(x, batch)

        # 3. Classifier
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin(x)
        return x

# 3. Train the Model (The "Real" Way)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Tox21GCN(dataset.num_node_features, dataset.num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loader = DataLoader(dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)

print(f"Training on {device} with Tox21 labels...")
print(f" - Batch Size: {TRAIN_BATCH_SIZE}")
print(f" - Epochs: {EPOCHS}")

model.train()
start_train = time.time()

for epoch in range(EPOCHS):
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        out = model(data.x.float(), data.edge_index, data.batch)
        
        # Tox21 has missing labels (NaNs). We must mask them out.
        y = data.y.float()
        is_labeled = ~torch.isnan(y)
        
        # Only calculate loss on valid labels
        loss = F.binary_cross_entropy_with_logits(out[is_labeled], y[is_labeled])
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss / len(loader):.4f}")
        
train_time = time.time() - start_train
print(f"Training Complete in {train_time:.2f} seconds.")

# 4. Save the Model
print("Saving model.pth...")
torch.save(model.state_dict(), 'model.pth')
print("Baseline model saved.")