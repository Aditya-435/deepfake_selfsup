# explain_relevancy.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

from config import IMG_SIZE, PATCH_SIZE
from data.datasets import FolderDeepfakeDataset
from models.vit_selfsup import SelfSupStudentTeacher
from models.graph_transformer import GraphTransformerClassifier
from utils.graph import build_knn_adjacency, adj_to_torch_dense

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    base_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])

    data_root = "data_root_train"
    val_ds = FolderDeepfakeDataset(data_root, split='val', transform=base_transform)

    # load models
    feature_extractor = SelfSupStudentTeacher().to(device)
    feature_extractor.load_state_dict(torch.load("checkpoints/selfsup_vit_epoch5.pth", map_location=device))
    feature_extractor.eval()

    classifier = GraphTransformerClassifier().to(device)
    classifier.load_state_dict(torch.load("checkpoints/graph_transformer_epoch10.pth", map_location=device))
    classifier.eval()

    adj_sparse = build_knn_adjacency()
    adj_dense = adj_to_torch_dense(adj_sparse, device=device)

    # choose an example
    img, label = val_ds[0]
    img_in = img.unsqueeze(0).to(device)
    with torch.no_grad():
        nodes = feature_extractor.extract_patches(img_in)  # 1,N,D

    nodes.requires_grad = True
    B, N, D = nodes.shape
    adj_batch = adj_dense.unsqueeze(0).expand(B, -1, -1)

    logits, attn_maps = classifier.forward_with_attn(nodes, adj_batch)
    # assume class index 1 is 'fake'
    score = logits[0, 1]
    score.backward()

    # node relevance = gradient norm
    grads = nodes.grad[0].detach().cpu().numpy()  # N,D
    relevance = np.linalg.norm(grads, axis=1)     # N
    relevance = (relevance - relevance.min()) / (relevance.max() - relevance.min() + 1e-9)

    grid_h = grid_w = IMG_SIZE // PATCH_SIZE
    heatmap = relevance.reshape(grid_h, grid_w)
    heatmap_up = np.kron(heatmap, np.ones((PATCH_SIZE, PATCH_SIZE)))

    img_np = np.transpose(img.numpy(), (1, 2, 0))

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img_np)
    plt.title(f"Input (label={label})")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(img_np)
    plt.imshow(heatmap_up, cmap='jet', alpha=0.5)
    plt.title("Node relevance (toy)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
