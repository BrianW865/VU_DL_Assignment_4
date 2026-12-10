# VU_DL_Assignment_4
Coding for assignment 4 of the Deeplearning subject from master AI 


The files are structured as followed:

- **Question 1:** Person 1 `part1_cora.py`      -> Cora graph properties
- **Question 2:** Person 1 `part1_cora.py`      -> Check if the data.edge_index is symmetric/undirected
- **Question 3:** Person 1 `part1_cora.py`      -> Build a sparse adjacency A with degree D (float32)
- **Question 4:** Person 2 -> Theory only       -> Explanation of the GCN propagation
- **Question 5:** Person 1 `part1_cora.py`      -> Compute the sparse normalized adjacency A
- **Question 6:** Person 1 `part1_cora.py`      -> Convert A to torch.sparse_coo_tensor()
- **Question 7:** Person 2 `models.py`          -> Implement a GCNLayer class (torch.spmm)
- **Question 8:** Person 2 `models.py`          -> Implement a 2-LAYER GCN class with ReLU
- **Question 9:** Person 1 `part1_cora.py`      -> Train the GCN on Cora + plot
- **Question 10:** Person 2 -> Theory only      -> Analysis of semi-supervised learning & splits
- **Question 11:** Person 3 `part2_proteins.py` -> Inspect the proteins dataset count & sample protein
- **Question 12:** Person 3 `part2_proteins.py` -> Create train_dataset, valid_dataset & test_dataset
- **Question 13:** Person 3 `part2_proteins.py` -> Implement get_a_norm() for a single graph
- **Question 14:** Person 3 `part2_proteins.py` -> Implement prepare_graphs_batch()
- **Question 15:** Person 2 `models.py`         -> Implement GraphClassifier class (torch_scatter)
- **Question 16:** Person 3 `part2_proteins.py` -> Train GraphClassifier + plot

- Person 1 -> 1,2,3,5,6,9
- Person 2 -> 4,7,8,10,15
- Person 3 -> 11,12,13,14,16
