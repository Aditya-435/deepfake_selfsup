# train_pretrain.py

import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from config import IMG_SIZE, PRETRAIN_EPOCHS, PRETRAIN_LR, BATCH_SIZE
from data.datasets import FolderDeepfakeDataset
from models.vit_selfsup import SelfSupStudentTeacher
from utils.train_utils import train_epoch_pretrain

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # augmentations for pretraining views
    augment = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.ToTensor(),
    ])

    # base transform for dataset (just resize + toTensor)
    base_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])

    data_root = "data_root_train"   # TODO: set to your real/fake folder
    train_ds = FolderDeepfakeDataset(data_root, split='train', transform=base_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

    model = SelfSupStudentTeacher().to(device)
    optimizer = torch.optim.Adam(model.student_backbone.parameters(), lr=PRETRAIN_LR)
    # include proj params too
    optimizer.add_param_group({'params': model.student_proj.parameters()})

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        loss = train_epoch_pretrain(model, train_loader, optimizer, device, augment)
        print(f"[Pretrain] Epoch {epoch}/{PRETRAIN_EPOCHS} - loss: {loss:.4f}")

        if epoch % 1 == 0:
            torch.save(model.state_dict(), f"checkpoints/selfsup_vit_epoch{epoch}.pth")

    print("Pretraining finished.")

if __name__ == "__main__":
    main()
