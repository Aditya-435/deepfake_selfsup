# train_classifier.py

import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from config import IMG_SIZE, BATCH_SIZE
from data.datasets import FolderDeepfakeDataset
from models.vit_selfsup import SelfSupStudentTeacher
from models.graph_transformer import GraphTransformerClassifier
from utils.graph import build_knn_adjacency, adj_to_torch_dense
from utils.train_utils import train_epoch_classifier, eval_classifier

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    base_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])

    data_root = "data_root_train"   # same as pretrain but can be different set
    train_ds = FolderDeepfakeDataset(data_root, split='train', transform=base_transform)
    val_ds = FolderDeepfakeDataset(data_root, split='val', transform=base_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # load pretrained selfsup model
    feature_extractor = SelfSupStudentTeacher().to(device)
    ckpt_path = "checkpoints/selfsup_vit_epoch5.pth"  # adjust
    state = torch.load(ckpt_path, map_location=device)
    feature_extractor.load_state_dict(state)

    # freeze student backbone + proj during classifier training
    for p in feature_extractor.parameters():
        p.requires_grad = False

    classifier = GraphTransformerClassifier().to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=2e-4)

    # adjacency
    adj_sparse = build_knn_adjacency()
    adj_dense = adj_to_torch_dense(adj_sparse, device=device)

    os.makedirs("checkpoints", exist_ok=True)

    EPOCHS = 10
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch_classifier(classifier, feature_extractor, adj_dense,
                                                       train_loader, optimizer, device)
        val_loss, val_acc = eval_classifier(classifier, feature_extractor, adj_dense,
                                            val_loader, device)
        print(f"[Cls] Epoch {epoch}/{EPOCHS} "
              f"- train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"- val loss {val_loss:.4f} acc {val_acc:.4f}")

        torch.save(classifier.state_dict(), f"checkpoints/graph_transformer_epoch{epoch}.pth")

    print("Classifier training done.")

if __name__ == "__main__":
    main()
