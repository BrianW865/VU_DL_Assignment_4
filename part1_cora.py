from torch_geometric.datasets import Planetoid
from scipy.sparse import coo_matrix, diags, identity
import numpy as np
import torch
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
print(f"Type of A_tilde_tensor: {type(A_tilde_tensor)}")
print(f"Shape of A_tilde_tensor: {A_tilde_tensor.shape}")
print(f"dtype of A_tilde_tensor: {A_tilde_tensor.dtype}")

#Try to print small slices and report the results
print(f"(First 5 rows and columns of A_tilde_tensor):")
print(f"\n{A_tilde_tensor.to_dense()[:5, :5]}")

