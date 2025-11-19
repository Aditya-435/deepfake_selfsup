# models/graph_transformer.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import EMBED_DIM, GCN_HIDDEN, TRANSFORMER_DEPTH, TRANSFORMER_HEADS, TRANSFORMER_MLP, NUM_CLASSES

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        # x: B, N, D ; adj: B, N, N
        Ax = torch.matmul(adj, x)  # B,N,D
        return F.relu(self.lin(Ax))


class GraphTransformerClassifier(nn.Module):
    """
    Simple version of the paper's graph+Transformer classifier:
    - GCN layers over node features
    - [CLS] token
    - Transformer blocks
    - Linear classifier on CLS
    """
    def __init__(self, node_dim=EMBED_DIM, gcn_hidden=GCN_HIDDEN,
                 depth=TRANSFORMER_DEPTH, heads=TRANSFORMER_HEADS,
                 mlp_dim=TRANSFORMER_MLP, num_classes=NUM_CLASSES):
        super().__init__()
        self.gcn1 = GCNLayer(node_dim, gcn_hidden)
        self.gcn2 = GCNLayer(gcn_hidden, gcn_hidden)
        self.cls_token = nn.Parameter(torch.randn(1, 1, gcn_hidden))

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'norm1': nn.LayerNorm(gcn_hidden),
                'attn': nn.MultiheadAttention(gcn_hidden, heads, batch_first=True),
                'norm2': nn.LayerNorm(gcn_hidden),
                'mlp': nn.Sequential(
                    nn.Linear(gcn_hidden, mlp_dim),
                    nn.GELU(),
                    nn.Linear(mlp_dim, gcn_hidden),
                )
            }))
        self.norm = nn.LayerNorm(gcn_hidden)
        self.fc = nn.Linear(gcn_hidden, num_classes)

    def forward(self, nodes, adj):
        # nodes: B, N, D ; adj: B, N, N
        x = self.gcn1(nodes, adj)
        x = self.gcn2(x, adj)
        B, N, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, x], dim=1)   # B,1+N,D

        for blk in self.layers:
            x_norm = blk['norm1'](tokens)
            attn_out, attn_weights = blk['attn'](x_norm, x_norm, x_norm)
            tokens = tokens + attn_out
            tokens = tokens + blk['mlp'](blk['norm2'](tokens))

        tokens = self.norm(tokens)
        cls_out = tokens[:, 0, :]
        logits = self.fc(cls_out)
        return logits

    def forward_with_attn(self, nodes, adj):
        """
        Return logits and list of attention maps for relevancy analysis.
        """
        x = self.gcn1(nodes, adj)
        x = self.gcn2(x, adj)
        B, N, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, x], dim=1)

        attn_maps = []
        for blk in self.layers:
            x_norm = blk['norm1'](tokens)
            attn_out, attn_weights = blk['attn'](x_norm, x_norm, x_norm, need_weights=True)
            attn_maps.append(attn_weights)   # B, num_heads, T, T
            tokens = tokens + attn_out
            tokens = tokens + blk['mlp'](blk['norm2'](tokens))

        tokens = self.norm(tokens)
        cls_out = tokens[:, 0, :]
        logits = self.fc(cls_out)
        return logits, attn_maps
