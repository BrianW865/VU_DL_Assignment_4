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