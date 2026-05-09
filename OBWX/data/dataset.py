import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class OBWXDataset(Dataset):
    def __init__(self, root, split, class_to_idx, transform=None, image_extensions=None):
        self.root = root
        self.split = split
        self.class_to_idx = class_to_idx
        self.transform = transform

        if image_extensions is None:
            self.image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        else:
            self.image_extensions = image_extensions

        self.samples = self._load_samples()

    def _load_samples(self):
        samples = []
        split_dir = os.path.join(self.root, self.split)

        if not os.path.exists(split_dir):
            return samples

        for class_name in os.listdir(split_dir):
            class_path = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_path) or class_name not in self.class_to_idx:
                continue

            class_idx = self.class_to_idx[class_name]

            for ext in self.image_extensions:
                for img_path in glob.glob(os.path.join(class_path, f"*{ext}")):
                    if os.path.getsize(img_path) > 0:
                        samples.append((img_path, class_idx))

        print(f"{self.split}: {len(samples)} samples, {len(set(c for _, c in samples))} classes")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            img = Image.open(img_path).convert('RGB')
            img = np.array(img)

            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            return img, label

        except Exception as e:
            return torch.zeros(3, 224, 224), -1


def get_transform(train=True, image_size=224):
    normalize = A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    if train:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.3),
            A.Rotate(limit=(-5, 5), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            normalize,
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            normalize,
            ToTensorV2()
        ])


def get_dataloaders(config):
    import json

    processed_root = config['data']['processed_root']
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']
    pin_memory = config['training']['pin_memory']
    image_size = config['augmentation']['train']['image_size']
    image_extensions = config.get('image_extensions', None)

    mapping_path = os.path.join(processed_root, "class_mapping.json")

    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            class_mapping = json.load(f)
        class_to_idx = class_mapping["class_to_idx"]
    else:
        train_dir = os.path.join(processed_root, "train")
        class_names = [d for d in os.listdir(train_dir)
                       if os.path.isdir(os.path.join(train_dir, d))]
        class_to_idx = {cls: i for i, cls in enumerate(sorted(class_names))}

    num_classes = len(class_to_idx)

    train_transform = get_transform(train=True, image_size=image_size)
    val_transform = get_transform(train=False, image_size=image_size)

    train_dataset = OBWXDataset(processed_root, "train", class_to_idx, train_transform, image_extensions)
    val_dataset = OBWXDataset(processed_root, "val", class_to_idx, val_transform, image_extensions)
    test_dataset = OBWXDataset(processed_root, "test", class_to_idx, val_transform, image_extensions)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)} | Classes: {num_classes}")

    return train_loader, val_loader, test_loader, num_classes