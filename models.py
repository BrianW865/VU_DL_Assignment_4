import torch
import torch.nn as nn


#---------------------------------------------------------------------------#
# Question 7
#---------------------------------------------------------------------------#

class GCNLayer(nn.Module):
    """One graph convolution: Z = A_hat X W."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.kaiming_uniform_(self.W)

    def forward(self, X, A_hat):
        XW = X @ self.W                  # (n, c) @ (c, d) -> (n, d)
        return torch.spmm(A_hat, XW)     # sparse (n, n) @ (n, d) -> (n, d)


#---------------------------------------------------------------------------#
# Question 8
#---------------------------------------------------------------------------#

class GCN(nn.Module):
    """Two GCN layers with a ReLU in between."""

    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.layer1 = GCNLayer(in_features, hidden_features)
        self.layer2 = GCNLayer(hidden_features, out_features)

    def forward(self, X, A_hat):
        H = torch.relu(self.layer1(X, A_hat))   # (n, c) -> (n, hidden)
        return self.layer2(H, A_hat)            # (n, hidden) -> (n, out)
