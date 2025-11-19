# data/datasets.py

import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import IMG_SIZE

class FolderDeepfakeDataset(Dataset):
    """
    Root folder structure:
      root/
        real/
          *.jpg/PNG
        fake/
          *.jpg/PNG
    """
    def __init__(self, root, split='train', transform=None, train_ratio=0.8):
        self.root = root
        self.transform = transform
        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
            ])

        self.samples = []
        for label_name, label in [('real', 0), ('fake', 1)]:
            class_dir = os.path.join(root, label_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(class_dir, fname), label))

        # deterministic split
        self.samples.sort()
        n = len(self.samples)
        split_idx = int(train_ratio * n)
        if split == 'train':
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label
