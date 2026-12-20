from torch_geometric.datasets import TUDataset

dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)

"""
print(f"Number of graphs in the PROTEINS dataset: {len(dataset)}")
protein = dataset[0]
print(protein)
print(protein.y.item())
print(protein.is_undirected())
"""

import torch

# Question 12
torch.random.manual_seed(0)
indices = torch.randperm(len(dataset))

n = len(dataset)
n_train = int(0.8 * n)                     # 890
n_valid = int(0.1 * n)                     # 111

train_indices = indices[:n_train]                      # first 80%
valid_indices = indices[n_train:n_train + n_valid]     # next 10%
test_indices  = indices[n_train + n_valid:]            # the rest (~10%)

train_dataset = dataset[train_indices]
valid_dataset = dataset[valid_indices]
test_dataset  = dataset[test_indices]

print(len(train_dataset), len(valid_dataset), len(test_dataset))   # 890 111 112




import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn


## Question 13: normalized adjacency matrix of a single graph
def get_a_norm(graph):
    """
    Return the normalized adjacency matrix A_hat = D~^(-1/2) (A + I) D~^(-1/2) of one graph,
    as a scipy.sparse matrix (COO, float32). Same steps as questions 3 and 5.
    """
    n = graph.num_nodes
    row, col = graph.edge_index.numpy()

    # Question 3: sparse adjacency matrix 
    A = sp.coo_matrix((np.ones(graph.num_edges, dtype=np.float32), (row, col)), shape=(n, n), dtype=np.float32)

    # Question 5: add self-loops and normalize with the degree matrix of A + I
    A_tilde = A + sp.identity(n, dtype=np.float32, format='coo')
    degrees = np.asarray(A_tilde.sum(axis=1), dtype=np.float32).flatten()
    D_inv_sqrt = sp.diags(np.power(degrees, -0.5), dtype=np.float32)

    A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt
    return sp.coo_matrix(A_hat, dtype=np.float32)


## Question 6 (needed for question 14)
def to_torch_sparse(coo):
    indices = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape, dtype=torch.float).coalesce()


## Question 14: one batch containing all graphs of a dataset
def prepare_graphs_batch(dataset):
    adj_matrices = []
    feature_matrices = []
    batch_indices = []
    labels = []

    for i, graph in enumerate(dataset):
        adj_matrices.append(get_a_norm(graph))
        feature_matrices.append(graph.x)
        batch_indices.append(torch.full((graph.num_nodes,), i, dtype=torch.long))
        labels.append(graph.y.float())

    A_B = sp.block_diag(adj_matrices).tocoo()
    A_B = to_torch_sparse(A_B)

    X = torch.cat(feature_matrices, dim=0)
    batch = torch.cat(batch_indices, dim=0)
    y = torch.cat(labels, dim=0)

    return A_B, X, batch, y


## Question 15 (person 2): GraphClassifier.

try:
    from models import GraphClassifier
    print('Using GraphClassifier from models.py')
except ImportError:
    print('GraphClassifier not found in models.py, using the local fallback version')

    try:
        from torch_scatter import scatter
    except ImportError:
        scatter = None

    class GCNLayer(nn.Module):
        def __init__(self, in_features, out_features):
            super().__init__()
            self.W = nn.Parameter(torch.empty(in_features, out_features))
            nn.init.kaiming_uniform_(self.W)

        def forward(self, X, A):
            return torch.spmm(A, X @ self.W)

    class GCN(nn.Module):
        def __init__(self, in_features, hidden, out_features):
            super().__init__()
            self.layer1 = GCNLayer(in_features, hidden)
            self.layer2 = GCNLayer(hidden, out_features)

        def forward(self, X, A):
            return self.layer2(torch.relu(self.layer1(X, A)), A)

    class GraphClassifier(nn.Module):
        def __init__(self, in_features, hidden, num_classes):
            super().__init__()
            self.gcn = GCN(in_features, hidden, hidden)
            self.linear = nn.Linear(hidden, num_classes)

        def forward(self, X, A, batch):
            h = torch.relu(self.gcn(X, A))                       # (num_nodes, hidden)
            num_graphs = int(batch.max()) + 1
            if scatter is not None:
                pooled = scatter(h, batch, dim=0, dim_size=num_graphs, reduce='max')
            else:
                index = batch.unsqueeze(-1).expand(-1, h.size(1))
                pooled = torch.zeros(num_graphs, h.size(1), device=h.device).scatter_reduce(
                    0, index, h, reduce='amax', include_self=False)
            return self.linear(pooled).squeeze(-1)               # (num_graphs,) logits



## Question 16: training
def accuracy(logits, y):
    predictions = (torch.sigmoid(logits) > 0.5).float()
    return (predictions == y).float().mean().item()



EPOCHS, LR, HIDDEN, SEED = 5000, 1e-3, 32, 0     # settings from the assignment

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

print('\n## Questions 13 and 14')
A_hat = get_a_norm(train_dataset[0])
print(f'get_a_norm(train_dataset[0]): {type(A_hat).__name__}, shape {A_hat.shape}, dtype {A_hat.dtype}')

A_train, X_train, b_train, y_train = prepare_graphs_batch(train_dataset)
A_valid, X_valid, b_valid, y_valid = prepare_graphs_batch(valid_dataset)
A_test,  X_test,  b_test,  y_test  = prepare_graphs_batch(test_dataset)
print(f'training batch: A_B {tuple(A_train.shape)}, X {tuple(X_train.shape)}, '
      f'batch {tuple(b_train.shape)}, labels {tuple(y_train.shape)}')

A_train, X_train, b_train, y_train = A_train.to(device), X_train.to(device), b_train.to(device), y_train.to(device)
A_valid, X_valid, b_valid, y_valid = A_valid.to(device), X_valid.to(device), b_valid.to(device), y_valid.to(device)
A_test,  X_test,  b_test,  y_test  = A_test.to(device),  X_test.to(device),  b_test.to(device),  y_test.to(device)

print('\n## Question 16')
torch.manual_seed(SEED)
model = GraphClassifier(dataset.num_node_features, HIDDEN, 1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.BCEWithLogitsLoss()

losses, val_accs = [], []
start = time.time()
for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model(X_train, A_train, b_train), y_train)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_acc = accuracy(model(X_valid, A_valid, b_valid), y_valid)

    losses.append(loss.item())
    val_accs.append(val_acc)

    if (epoch + 1) % 500 == 0 or epoch == 0:
        print(f'epoch {epoch + 1:5}/{EPOCHS}   loss {loss.item():.4f}   '
              f'val. accuracy {val_acc:.4f}   time {time.time() - start:.0f}s')

model.eval()
with torch.no_grad():
    train_acc = accuracy(model(X_train, A_train, b_train), y_train)
    test_acc = accuracy(model(X_test, A_test, b_test), y_test)

best_epoch = int(np.argmax(val_accs)) + 1
summary = (f'epochs={EPOCHS} lr={LR} hidden={HIDDEN}\n'
           f'final training loss: {losses[-1]:.4f}\n'
           f'final training accuracy: {train_acc:.4f}\n'
           f'final validation accuracy: {val_accs[-1]:.4f}\n'
           f'best validation accuracy: {max(val_accs):.4f} (epoch {best_epoch})\n'
           f'test accuracy: {test_acc:.4f}\n'
           f'training time: {time.time() - start:.0f}s\n')
print('\n' + summary)
with open('q16_results.txt', 'w') as f:
    f.write(summary)

# Plot: training loss and validation accuracy per epoch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(range(1, EPOCHS + 1), losses)
ax1.set_xlabel('epoch')
ax1.set_ylabel('training loss (BCE)')
ax1.set_title('Training loss')
ax2.plot(range(1, EPOCHS + 1), val_accs)
ax2.set_xlabel('epoch')
ax2.set_ylabel('validation accuracy')
ax2.set_title('Validation accuracy')
fig.tight_layout()
fig.savefig('q16_training.png', dpi=150)
print('Saved q16_training.png and q16_results.txt')