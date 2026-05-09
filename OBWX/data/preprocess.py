import os
import sys
import shutil
import json
import random
import numpy as np
import cv2
from PIL import Image, ImageEnhance
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import get_config


class AncientTextNormalizer:
    @staticmethod
    def normalize_to_white_black(img_array):
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array.copy()

        mean_brightness = np.mean(gray)
        if mean_brightness < 100:
            normalized = 255 - gray
        else:
            normalized = gray

        h, w = normalized.shape
        corners = [
            normalized[0:h // 20, 0:w // 20],
            normalized[0:h // 20, -w // 20:],
            normalized[-h // 20:, 0:w // 10],
            normalized[-h // 20:, -w // 10:]
        ]
        corner_brightness = np.mean([np.mean(c) for c in corners])
        if corner_brightness < 128:
            normalized = 255 - normalized

        return normalized

    @staticmethod
    def enhance_text_clarity(img_array):
        img_pil = Image.fromarray(img_array)
        enhancer = ImageEnhance.Contrast(img_pil)
        img_pil = enhancer.enhance(1.2)
        enhancer = ImageEnhance.Sharpness(img_pil)
        img_pil = enhancer.enhance(1.1)
        return np.array(img_pil)

    @staticmethod
    def clean_background(img_array):
        white_mask = img_array > 220
        img_array[white_mask] = 255
        return img_array


def get_conservative_augmentation(image_size=224):
    return A.Compose([
        A.LongestMaxSize(max_size=256, interpolation=cv2.INTER_LANCZOS4),
        A.PadIfNeeded(min_height=256, min_width=256,
                      border_mode=cv2.BORDER_CONSTANT, value=255, p=1.0),
        A.RandomCrop(height=image_size, width=image_size, p=1.0),
        A.OneOf([
            A.Affine(scale=(0.98, 1.02), translate_percent=(0.01, 0.01),
                     rotate=(-1, 1), shear=(-0.5, 0.5), p=1.0),
            A.NoOp(p=0.5),
        ], p=0.3),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=1.0),
            A.NoOp(p=0.7),
        ], p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_basic_transform(image_size=224):
    return A.Compose([
        A.LongestMaxSize(max_size=256, interpolation=cv2.INTER_LANCZOS4),
        A.PadIfNeeded(min_height=256, min_width=256,
                      border_mode=cv2.BORDER_CONSTANT, value=255, p=1.0),
        A.CenterCrop(height=image_size, width=image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def process_single_image(img_path, do_augment=False, augmentation=None, image_size=224):
    try:
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img)

        normalized = AncientTextNormalizer.normalize_to_white_black(img_array)
        enhanced = AncientTextNormalizer.enhance_text_clarity(normalized)
        cleaned = AncientTextNormalizer.clean_background(enhanced)

        if do_augment and augmentation:
            img_3ch = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
            transformed = augmentation(image=img_3ch)
        else:
            basic_transform = get_basic_transform(image_size)
            img_3ch = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
            transformed = basic_transform(image=img_3ch)

        img_array = transformed["image"].numpy().transpose(1, 2, 0) * 255
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        if img_array.shape[2] == 1:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

        return img_array

    except Exception as e:
        print(f"Failed: {img_path}: {e}")
        return None


def preprocess():
    config = get_config()

    raw_root = config['data']['raw_root']
    processed_root = config['data']['processed_root']
    train_ratio = config['split']['train_ratio']
    val_ratio = config['split']['val_ratio']
    min_images = config['split']['min_images_per_class']
    max_images = config['split']['max_images_per_class']
    image_size = config['augmentation']['train']['image_size']
    image_extensions = config.get('image_extensions', ['.jpg', '.jpeg', '.png'])

    print("=" * 60)
    print("OBWX Data Preprocessing")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        split_dir = os.path.join(processed_root, split)
        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)
        os.makedirs(split_dir)

    if not os.path.exists(raw_root):
        raise FileNotFoundError(f"Raw data not found: {raw_root}")

    class_names = [d for d in os.listdir(raw_root)
                   if os.path.isdir(os.path.join(raw_root, d))]
    class_names.sort()
    class_to_idx = {cls: i for i, cls in enumerate(class_names)}

    augmentation = get_conservative_augmentation(image_size)
    stats = {'processed': 0, 'total_images': 0}

    for class_name in tqdm(class_names, desc="Processing"):
        class_path = os.path.join(raw_root, class_name)

        image_files = []
        for ext in image_extensions:
            for f in os.listdir(class_path):
                if f.lower().endswith(ext.lower()):
                    image_files.append(os.path.join(class_path, f))

        if not image_files:
            continue

        original_count = len(image_files)

        if original_count < min_images:
            target_count = min_images
            do_augment = True
        elif original_count < 8:
            target_count = min(original_count * 2, max_images)
            do_augment = True
        elif original_count < 20:
            target_count = min(int(original_count * 1.5), max_images)
            do_augment = True
        else:
            target_count = min(original_count, max_images)
            do_augment = False

        processed_images = []

        for img_path in image_files:
            img_array = process_single_image(img_path, do_augment=False, image_size=image_size)
            if img_array is not None:
                processed_images.append(img_array)

        if do_augment and len(processed_images) < target_count:
            needed = target_count - len(processed_images)
            for _ in range(needed):
                img_path = random.choice(image_files)
                img_array = process_single_image(img_path, do_augment=True,
                                                 augmentation=augmentation, image_size=image_size)
                if img_array is not None:
                    processed_images.append(img_array)

        if len(processed_images) < target_count and processed_images:
            while len(processed_images) < target_count:
                processed_images.append(random.choice(processed_images))

        if not processed_images:
            continue

        processed_images = processed_images[:target_count]
        random.shuffle(processed_images)
        n_total = len(processed_images)

        if n_total < 3:
            splits = [("train", processed_images)]
        else:
            n_train = max(1, int(n_total * train_ratio))
            n_val = max(1, int(n_total * val_ratio))
            n_test = n_total - n_train - n_val
            splits = [
                ("train", processed_images[:n_train]),
                ("val", processed_images[n_train:n_train + n_val]),
                ("test", processed_images[n_train + n_val:])
            ]

        for split_name, images in splits:
            if not images:
                continue
            split_dir = os.path.join(processed_root, split_name, class_name)
            os.makedirs(split_dir, exist_ok=True)
            for i, img in enumerate(images):
                img_pil = Image.fromarray(img)
                img_pil.save(os.path.join(split_dir, f"{class_name}_{i:04d}.jpg"), quality=95)

        stats['processed'] += 1
        stats['total_images'] += len(processed_images)

    mapping_path = os.path.join(processed_root, "class_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump({
            "dataset_name": config['dataset']['name'],
            "dataset_version": config['dataset']['version'],
            "class_to_idx": class_to_idx,
            "idx_to_class": {v: k for k, v in class_to_idx.items()},
            "total_classes": stats['processed'],
            "total_images": stats['total_images']
        }, f, indent=2)

    print(f"\nDone! Classes: {stats['processed']}, Images: {stats['total_images']}")
    return stats


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    preprocess()
