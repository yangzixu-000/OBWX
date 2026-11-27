import os
import sys
import shutil
import json
import random
import logging
import numpy as np
import cv2
from PIL import Image, ImageEnhance
from tqdm import tqdm
import albumentations as A

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import get_config

DEFAULT_GLOBAL_THRESHOLD = 100
DEFAULT_CORNER_THRESHOLD = 128
DEFAULT_BG_CLEAN_THRESHOLD = 220
DEFAULT_BG_DARK_THRESHOLD = 190
DEFAULT_MIN_IMAGES = 15
DEFAULT_IMAGE_SIZE = 224
JPEG_QUALITY = 95
AUGMENT_ROTATE_RANGE = (-1, 1)
AUGMENT_SCALE_RANGE = (0.98, 1.02)
AUGMENT_SHEAR_RANGE = (-0.5, 0.5)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def add_gaussian_noise(img_array, sigma=20):

    mu = 0.0
    noise = np.random.normal(mu, sigma, img_array.shape)
    imgnoise = img_array.astype(np.float32) + noise
    imgnoise = np.clip(imgnoise, 0, 255).astype(np.uint8)
    return imgnoise

def add_salt_pepper_noise(img_array, amount=0.015):

    result = img_array.copy()
    num_pixels = img_array.size
    num_salt = int(num_pixels * amount / 2)
    num_pepper = int(num_pixels * amount / 2)

    coords = [np.random.randint(0, i, num_salt) for i in img_array.shape]
    result[tuple(coords)] = 255
    coords = [np.random.randint(0, i, num_pepper) for i in img_array.shape]
    result[tuple(coords)] = 0

    return result

class AncientTextNormalizer:

    @staticmethod
    def normalize_to_white_black(img_array):
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array.copy()

        h, w = gray.shape
        corner_h, corner_w = max(5, h // 20), max(5, w // 20)

        corners = [
            gray[:corner_h, :corner_w],
            gray[:corner_h, -corner_w:],
            gray[-corner_h:, :corner_w],
            gray[-corner_h:, -corner_w:]
        ]
        corner_mean = np.mean([np.mean(c) for c in corners])
        global_mean = np.mean(gray)

        if global_mean < DEFAULT_GLOBAL_THRESHOLD or corner_mean < DEFAULT_CORNER_THRESHOLD:
            gray = 255 - gray

        return gray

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
        result = img_array.copy()
        white_mask = result > DEFAULT_BG_CLEAN_THRESHOLD
        result[white_mask] = 255

        h, w = result.shape
        corner_h, corner_w = max(10, h // 20), max(10, w // 20)
        corners = [
            result[:corner_h, :corner_w],
            result[:corner_h, -corner_w:],
            result[-corner_h:, :corner_w],
            result[-corner_h:, -corner_w:]
        ]
        corner_mean = np.mean([np.mean(c) for c in corners])

        if corner_mean < DEFAULT_BG_DARK_THRESHOLD:
            binary = cv2.adaptiveThreshold(
                img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 15, 3
            )
            result = np.minimum(result, binary)

        return result

def get_conservative_augmentation(image_size=DEFAULT_IMAGE_SIZE):

    return A.Compose([
        A.LongestMaxSize(max_size=256, interpolation=cv2.INTER_LANCZOS4),
        A.PadIfNeeded(
            min_height=256, min_width=256,
            border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255), p=1.0
        ),
        A.RandomCrop(height=image_size, width=image_size, p=1.0),
        A.Affine(
            scale=AUGMENT_SCALE_RANGE,
            translate_percent=(0.01, 0.01),
            rotate=AUGMENT_ROTATE_RANGE,
            shear=AUGMENT_SHEAR_RANGE,
            p=1.0
        ),
    ])

def get_basic_transform(image_size=DEFAULT_IMAGE_SIZE):

    return A.Compose([
        A.LongestMaxSize(max_size=256, interpolation=cv2.INTER_LANCZOS4),
        A.PadIfNeeded(
            min_height=256, min_width=256,
            border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255), p=1.0
        ),
        A.CenterCrop(height=image_size, width=image_size),
    ])

_BASIC_TRANSFORM = None
_CONSERVATIVE_AUG = None
_CURRENT_IMAGE_SIZE = None

def get_global_transforms(image_size=DEFAULT_IMAGE_SIZE):
    global _BASIC_TRANSFORM, _CONSERVATIVE_AUG, _CURRENT_IMAGE_SIZE

    if _BASIC_TRANSFORM is None or _CURRENT_IMAGE_SIZE != image_size:
        _BASIC_TRANSFORM = get_basic_transform(image_size)
        _CONSERVATIVE_AUG = get_conservative_augmentation(image_size)
        _CURRENT_IMAGE_SIZE = image_size

    return _BASIC_TRANSFORM, _CONSERVATIVE_AUG

def process_single_image(img_path, do_augment=False, image_size=DEFAULT_IMAGE_SIZE):
    try:
        img = Image.open(img_path)

        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
        else:
            img = img.convert('RGB')

        img_array = np.array(img)

        normalized = AncientTextNormalizer.normalize_to_white_black(img_array)
        enhanced = AncientTextNormalizer.enhance_text_clarity(normalized)
        cleaned = AncientTextNormalizer.clean_background(enhanced)

        img_3ch = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)

        basic_transform, conservative_aug = get_global_transforms(image_size)

        if do_augment:
            transformed = conservative_aug(image=img_3ch)
        else:
            transformed = basic_transform(image=img_3ch)

        return True, transformed["image"], None

    except Exception as e:
        return False, None, str(e)

def split_and_augment_class(original_images, class_name, config, failed_log=None):

    from collections import Counter

    original_count = len(original_images)
    min_images = config.get('split', {}).get('min_images_per_class', DEFAULT_MIN_IMAGES)
    image_size = config.get('augmentation', {}).get('train', {}).get('image_size', DEFAULT_IMAGE_SIZE)
    train_ratio = config.get('split', {}).get('train_ratio', 0.70)
    val_ratio = config.get('split', {}).get('val_ratio', 0.15)

    stats_info = {
        'original_count': original_count,
        'train_success': 0,
        'train_failed': 0,
        'val_success': 0,
        'val_failed': 0,
        'test_success': 0,
        'test_failed': 0,
        'is_all_train': False,
        'failed_files': []
    }

    path_order = Counter()
    clean_paths = []
    dup_copy_paths = []

    for p in original_images:
        k = os.path.normpath(p)
        path_order[k] += 1
        if path_order[k] == 1:
            clean_paths.append(p)
        else:
            dup_copy_paths.append(p)

    unique_count = len(clean_paths)

    all_entries = []
    for p in clean_paths:
        all_entries.append((p, False))
    for p in dup_copy_paths:
        all_entries.append((p, True))

    random.shuffle(all_entries)

    n_total = len(all_entries)

    if n_total < 3:
        logger.info(f"  {class_name}: {n_total} total images (after double), all to train set")
        train_entries = all_entries
        val_entries = []
        test_entries = []
        stats_info['is_all_train'] = True
    else:
        n_train = max(1, int(n_total * train_ratio))
        n_val = max(1, int(n_total * val_ratio))
        n_test = n_total - n_train - n_val

        if n_test < 1:
            n_train -= 1
            n_test = 1
        if n_train < 1:
            n_train = 1
            n_val = max(1, n_total - n_train - 1)
            n_test = n_total - n_train - n_val
            if n_test < 1:
                n_val -= 1
                n_test = 1

        train_entries = all_entries[:n_train]
        val_entries = all_entries[n_train:n_train + n_val]
        test_entries = all_entries[n_train + n_val:]

    train_clean_count = sum(1 for _, is_noise in train_entries if not is_noise)
    if train_clean_count < min_images:
        need_extra = min_images - train_clean_count
        clean_in_train = [p for p, is_noise in train_entries if not is_noise]
        for _ in range(need_extra):
            src = random.choice(clean_in_train) if clean_in_train else random.choice(clean_paths)
            train_entries.append((src, 'augment'))

    def process_entries(entries):
        imgs = []
        succ = 0
        fail = 0
        noise_order = 0
        for p, flag in entries:
            if flag == 'augment':
                success, img_arr, err = process_single_image(p, do_augment=True, image_size=image_size)
            else:
                success, img_arr, err = process_single_image(p, do_augment=False, image_size=image_size)

            if success and img_arr is not None:
                if flag is True:

                    noise_order += 1
                    if noise_order % 2 == 1:
                        img_arr = add_gaussian_noise(img_arr)
                    else:
                        img_arr = add_salt_pepper_noise(img_arr)
                imgs.append(img_arr)
                succ += 1
            else:
                fail += 1
        return imgs, succ, fail

    train_imgs, ts, tf = process_entries(train_entries)
    stats_info['train_success'] = ts
    stats_info['train_failed'] = tf

    val_imgs, vs, vf = process_entries(val_entries)
    stats_info['val_success'] = vs
    stats_info['val_failed'] = vf

    for p, _ in val_entries:
        pass

    test_imgs, ss, sf = process_entries(test_entries)
    stats_info['test_success'] = ss
    stats_info['test_failed'] = sf

    return train_imgs, val_imgs, test_imgs, stats_info

def preprocess():
    config = get_config()

    raw_root = config.get('data', {}).get('raw_root', './data/obwx_raw')
    processed_root = config.get('data', {}).get('processed_root', './data/obwx_processed')
    image_extensions = config.get('image_extensions', ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'])
    image_size = config.get('augmentation', {}).get('train', {}).get('image_size', DEFAULT_IMAGE_SIZE)

    print("=" * 60)
    print("OBWX Data Preprocessing")
    print("=" * 60)
    print(f"Raw data:   {raw_root}")
    print(f"Output:     {processed_root}")
    print(f"Image size: {image_size}")
    print("Processing: white background + black text (only one inversion)")
    print("           : dup-copy -> add noise -> merge clean+noisy")
    print("           : whole set shuffle -> split 70/15/15")
    print("           : noisy imgs allowed in train/val/test (no constraint)")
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

    stats = {
        'total_classes': len(class_names),
        'total_train': 0,
        'total_val': 0,
        'total_test': 0,
        'classes_all_train': 0,
        'classes_with_val': 0,
        'classes_with_test': 0,
        'total_train_failed': 0,
        'total_val_failed': 0,
        'total_test_failed': 0,
        'empty_classes': 0,
    }
    all_failed_files = {}
    class_stats = {}

    for class_name in tqdm(class_names, desc="Processing"):
        class_path = os.path.join(raw_root, class_name)

        image_files = []
        for ext in image_extensions:
            for f in os.listdir(class_path):
                if f.lower().endswith(ext.lower()):
                    image_files.append(os.path.join(class_path, f))

        if not image_files:
            logger.warning(f"  {class_name}: no images found, skipping")
            stats['empty_classes'] += 1
            continue

        train_imgs, val_imgs, test_imgs, info = split_and_augment_class(
            image_files, class_name, config
        )

        if info['failed_files']:
            all_failed_files[class_name] = info['failed_files']

        class_stats[class_name] = {
            'original': info['original_count'],
            'train_success': info['train_success'],
            'train_failed': info['train_failed'],
            'val_success': info['val_success'],
            'val_failed': info['val_failed'],
            'test_success': info['test_success'],
            'test_failed': info['test_failed'],
        }

        stats['total_train_failed'] += info['train_failed']
        stats['total_val_failed'] += info['val_failed']
        stats['total_test_failed'] += info['test_failed']

        if info['is_all_train']:
            stats['classes_all_train'] += 1

        if train_imgs:
            train_dir = os.path.join(processed_root, "train", class_name)
            os.makedirs(train_dir, exist_ok=True)
            for i, img in enumerate(train_imgs):
                if img is not None:
                    Image.fromarray(img).save(
                        os.path.join(train_dir, f"{i:04d}.jpg"), quality=JPEG_QUALITY
                    )
            stats['total_train'] += len(train_imgs)

        if val_imgs:
            val_dir = os.path.join(processed_root, "val", class_name)
            os.makedirs(val_dir, exist_ok=True)
            for i, img in enumerate(val_imgs):
                if img is not None:
                    Image.fromarray(img).save(
                        os.path.join(val_dir, f"{i:04d}.jpg"), quality=JPEG_QUALITY
                    )
            stats['total_val'] += len(val_imgs)
            stats['classes_with_val'] += 1

        if test_imgs:
            test_dir = os.path.join(processed_root, "test", class_name)
            os.makedirs(test_dir, exist_ok=True)
            for i, img in enumerate(test_imgs):
                if img is not None:
                    Image.fromarray(img).save(
                        os.path.join(test_dir, f"{i:04d}.jpg"), quality=JPEG_QUALITY
                    )
            stats['total_test'] += len(test_imgs)
            stats['classes_with_test'] += 1

    mapping_path = os.path.join(processed_root, "class_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump({
            "dataset_name": config.get('dataset', {}).get('name', 'OBWX'),
            "dataset_version": config.get('dataset', {}).get('version', 'v1.0'),
            "class_to_idx": class_to_idx,
            "idx_to_class": {v: k for k, v in class_to_idx.items()},
            "total_classes": stats['total_classes'],
            "total_train": stats['total_train'],
            "total_val": stats['total_val'],
            "total_test": stats['total_test']
        }, f, indent=2)

    stats_path = os.path.join(processed_root, "preprocess_stats.json")
    with open(stats_path, "w") as f:
        json.dump({
            'summary': stats,
            'class_stats': class_stats,
            'failed_files': all_failed_files
        }, f, indent=2)

    failed_txt_path = None
    if all_failed_files:
        failed_txt_path = os.path.join(processed_root, "failed_files.txt")
        with open(failed_txt_path, "w") as f:
            f.write("===== Failed Images Log =====\n\n")
            for class_name, files in all_failed_files.items():
                f.write(f"Class: {class_name} ({len(files)} failed)\n")
                for file_path, err in files:
                    f.write(f"  {file_path}: {err}\n")
                f.write("\n")
        logger.warning(f"Failed files logged to: {failed_txt_path}")

    print("\n" + "=" * 60)
    print("Preprocessing completed!")
    print("=" * 60)
    print(f"Total classes:           {stats['total_classes']}")
    print(f"Training images:         {stats['total_train']}")
    print(f"Validation images:       {stats['total_val']}")
    print(f"Test images:             {stats['total_test']}")
    print(f"Classes all in train:    {stats['classes_all_train']}")
    print(f"Classes with val:        {stats['classes_with_val']}")
    print(f"Classes with test:       {stats['classes_with_test']}")
    print(f"Train failed images:     {stats['total_train_failed']}")
    print(f"Val failed images:       {stats['total_val_failed']}")
    print(f"Test failed images:      {stats['total_test_failed']}")
    print(f"Empty classes:           {stats['empty_classes']}")
    if failed_txt_path:
        print(f"Failed files logged:     {failed_txt_path}")
    print("=" * 60)

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    preprocess()
