from torch_geometric.datasets import Planetoid
from scipy.sparse import coo_matrix, diags, identity
import numpy as np
import torch
import torch.nn as nn
import csv 
import matplotlib.pyplot as plt
data = Planetoid(root='data/Planetoid', name='Cora')[0]

#---------------------------------------------------------------------------#
# Question 1 
#---------------------------------------------------------------------------#

'''
print(data)
print(f"Number of nodes: {data.num_nodes}")
print(f"Number of edges: {data.num_edges}")
print(f"Number of features: {data.num_features}")
print(f"Number of classes: {data.y.max().item() + 1}")
'''


#---------------------------------------------------------------------------#
# Question 2
#---------------------------------------------------------------------------#

#print(data.edge_index)

'''
Prints:
tensor([[ 633, 1862, 2582,  ...,  598, 1473, 2706],
        [   0,    0,    0,  ..., 2707, 2707, 2707]])

So top row = source, bottom row = target
'''

'''
edges = data.edge_index.t().tolist()

for source, target in edges:
    if [target, source] not in edges:
        print(f"Edge ({source}, {target}) is not bidirectional.")

print("All edges are bidirectional if no output is printed above.")
'''

#---------------------------------------------------------------------------#
# Question 3
#---------------------------------------------------------------------------#
edges_array = data.edge_index.numpy() #2D np array
num_nodes = data.num_nodes #matrix must be (num_nodes, num_nodes)
data_ones = np.ones(edges_array.shape[1], dtype=np.float32) 

# use -> coo_matrix((data, (row, col)), [shape=(M, N)])
row = edges_array[0]
col = edges_array[1]
adjacency_matrix = coo_matrix((data_ones, (row, col)), shape=(num_nodes, num_nodes))

assert adjacency_matrix.shape == (num_nodes, num_nodes)
assert adjacency_matrix.dtype == np.float32
#print(adjacency_matrix)

number_of_connections = adjacency_matrix.sum(axis=1).A1
degree_matrix = diags(number_of_connections, dtype=np.float32)

assert degree_matrix.shape == (num_nodes, num_nodes)
assert degree_matrix.dtype == np.float32
#print(degree_matrix)

#---------------------------------------------------------------------------#
# Question 5
#---------------------------------------------------------------------------#

#1. A_tilde = A + I_n
#2. D_tilde = degree matrix with A_tilde as adjacency matrix
#3. A_tilde = D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2)

#1
A_tilde = adjacency_matrix + identity(num_nodes, dtype=np.float32)

#2
nr_connections = A_tilde.sum(axis=1).A1 #count the number of connections per node (columns), return as array
D_tilde = diags(nr_connections, dtype=np.float32)

#3
normalized_D_tilde = D_tilde.power(-0.5)
normalized_A_tilde = (normalized_D_tilde @ A_tilde @ normalized_D_tilde).tocoo()

assert normalized_A_tilde.shape == (num_nodes, num_nodes)
assert normalized_A_tilde.dtype == np.float32
assert normalized_A_tilde.format == 'coo'

#---------------------------------------------------------------------------#
# Question 6
#---------------------------------------------------------------------------#

# torch.sparse_coo_tensor(indices, values, size=None, *, dtype=None, device=None, pin_memory=False, requires_grad=False, check_invariants=None, is_coalesced=None)
# so get: indices, values, size, dtype = float

indices = torch.tensor(np.vstack([normalized_A_tilde.row, normalized_A_tilde.col]), dtype=torch.long)
values = torch.tensor(normalized_A_tilde.data, dtype=torch.float)
size = torch.Size([num_nodes, num_nodes])
dtype = torch.float

A_tilde_tensor = torch.sparse_coo_tensor(indices, values, size=size, dtype=dtype)     

#Inspect the result by printing its type
'''
print(f"Type of A_tilde_tensor: {type(A_tilde_tensor)}")
print(f"Shape of A_tilde_tensor: {A_tilde_tensor.shape}")
print(f"dtype of A_tilde_tensor: {A_tilde_tensor.dtype}")
'''
#Try to print small slices and report the results
'''
print(f"(First 5 rows and columns of A_tilde_tensor):")
print(f"\n{A_tilde_tensor.to_dense()[:5, :5]}")
'''

#---------------------------------------------------------------------------#
# Question 9
#---------------------------------------------------------------------------#
def compute_accuracy(output, labels, mask):
    predicted = torch.argmax(output[mask], dim=1)
    correct = (predicted == labels[mask]).sum().item()
    total = mask.sum().item()
    accuracy = correct / total
    return accuracy

num_classes = int(data.y.max().item() + 1)
model = GCN(nr_in_features=data.num_features, hidden_features=32, nr_out_features=num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

train_loss = []
val_accuracy = []
epochs = 100

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    output = model(data.x, A_tilde_tensor)
    loss = criterion(output[data.train_mask], data.y[data.train_mask])
    
    loss.backward()
    optimizer.step()
    
    train_loss.append(loss.item())
    
    model.eval()
    with torch.no_grad():
        val_output = model(data.x, A_tilde_tensor)
        val_acc = compute_accuracy(val_output, data.y, data.val_mask)
        val_accuracy.append(val_acc)

model.eval()
with torch.no_grad():
    test_output = model(data.x, A_tilde_tensor)
    test_acc = compute_accuracy(test_output, data.y, data.test_mask)

print(f"Final Test Accuracy: {test_acc * 100:.2f}%")
print(f"Final validation Accuracy: {val_accuracy[-1] * 100:.2f}%")

with open('results_cora.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Epoch', 'Training Loss', 'Validation Accuracy'])
    for epoch in range(epochs):
        writer.writerow([epoch + 1, train_loss[epoch], val_accuracy[epoch]])

    writer.writerow([])
    writer.writerow(['Final Test Accuracy', test_acc])
print("Results saved to: results_cora.csv")

#make tables for the accuracy and loss
fig, ax1 = plt.subplots(figsize=(8,5))
color1 = 'tab:blue'
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Training Loss', color=color1)
line1 = ax1.plot(range(1, epochs + 1), train_loss, color=color1, label="Training Loss")
ax1.tick_params(axis='y', labelcolor=color1)

ax2 = ax1.twinx()
color2 = 'tab:red'
ax2.set_ylabel('Validation Accuracy', color=color2)
line2 = ax2.plot(range(1, epochs + 1), val_accuracy, color=color2, label="Validation Accuracy")
ax2.tick_params(axis='y', labelcolor=color2)

lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='center right')

plt.title('Training Loss and Validation Accuracy over Epochs')
fig.tight_layout()
plt.savefig('cora_training_results.png', dpi=300)
plt.show()
