from torch_geometric.datasets import Planetoid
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

print(data.edge_index)

'''
Prints:
tensor([[ 633, 1862, 2582,  ...,  598, 1473, 2706],
        [   0,    0,    0,  ..., 2707, 2707, 2707]])

So top row = source, bottom row = target
'''

edges = data.edge_index.t().tolist()

for source, target in edges:
    if [target, source] not in edges:
        print(f"Edge ({source}, {target}) is not bidirectional.")

print("All edges are bidirectional if no output is printed above.")

#---------------------------------------------------------------------------#
# Question 3
#---------------------------------------------------------------------------#