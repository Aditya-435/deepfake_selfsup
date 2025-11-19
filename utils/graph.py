# utils/graph.py

import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph
import scipy.sparse as sp

from config import IMG_SIZE, PATCH_SIZE, K_NEIGHBORS

def patch_grid_coords(img_size=IMG_SIZE, patch_size=PATCH_SIZE):
    H = W = img_size // patch_size
    coords = []
    for r in range(H):
        for c in range(W):
            cy = r * patch_size + patch_size / 2
            cx = c * patch_size + patch_size / 2
            coords.append((cx, cy))
    coords = np.array(coords)   # N x 2
    return coords

def build_knn_adjacency(K=K_NEIGHBORS, include_self=True):
    coords = patch_grid_coords()
    adj = kneighbors_graph(coords, K, mode='connectivity', include_self=include_self)
    return adj  # scipy CSR matrix (N, N)

def adj_to_torch_dense(adj_sparse: sp.csr_matrix, device='cuda'):
    A = adj_sparse.toarray().astype(np.float32)
    # row normalize
    row_sum = A.sum(1, keepdims=True) + 1e-6
    A = A / row_sum
    A = torch.tensor(A, device=device)
    return A
