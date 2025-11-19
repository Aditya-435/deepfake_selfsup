# utils/train_utils.py

import torch
import torch.nn.functional as F

def train_epoch_pretrain(model, dataloader, optimizer, device, augment_fn):
    model.train()
    total_loss = 0.0
    for imgs, _ in dataloader:
        imgs = imgs.to(device)
        # build two views per image
        v1 = torch.stack([augment_fn(img) for img in imgs]).to(device)
        v2 = torch.stack([augment_fn(img) for img in imgs]).to(device)
        loss = model(v1, v2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(dataloader.dataset)

def train_epoch_classifier(model, feature_extractor, adj_dense, dataloader, optimizer, device):
    model.train()
    feature_extractor.eval()
    total_loss, total_correct = 0.0, 0
    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            patch_feats = feature_extractor.extract_patches(imgs)  # B,N,D
        B = patch_feats.size(0)
        nodes = patch_feats   # B,N,D
        adj_batch = adj_dense.unsqueeze(0).expand(B, -1, -1)
        logits = model(nodes, adj_batch)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * B
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
    return total_loss / len(dataloader.dataset), total_correct / len(dataloader.dataset)

@torch.no_grad()
def eval_classifier(model, feature_extractor, adj_dense, dataloader, device):
    model.eval()
    feature_extractor.eval()
    total_loss, total_correct = 0.0, 0
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        patch_feats = feature_extractor.extract_patches(imgs)
        B = patch_feats.size(0)
        nodes = patch_feats
        adj_batch = adj_dense.unsqueeze(0).expand(B, -1, -1)
        logits = model(nodes, adj_batch)
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item() * B
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
    return total_loss / len(dataloader.dataset), total_correct / len(dataloader.dataset)
