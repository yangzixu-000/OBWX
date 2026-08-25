# OBWX: Ancient Chinese Character Recognition Benchmark

This repository provides the complete training and evaluation code for the OBWX ancient Chinese character dataset. The OBWX dataset covers four historical stages of Chinese characters: Oracle Bone Script, Bronze Script, Warring States Script, and Small Seal Script, with a total of 74,047 images across 6,650 categories. The codebase supports 12 deep learning models, including classic CNNs, modern CNNs, vision transformers, and custom hybrid architectures.

---

## Project Structure

OBWX/
├── config.yaml                  # Main configuration file
├── data/
│   ├── preprocess.py            # Data preprocessing (normalization, split, offline augmentation)
│   └── dataset.py               # Dataset & DataLoader (single GPU / DDP support)
├── models/
│   ├── cnn_models.py            # ResNet18, EfficientNet-B3, DenseNet121 & utility functions
│   ├── transformer_models.py    # ViT-B/16, Swin Transformer
│   ├── modern_models.py         # ConvNeXt-Tiny, EfficientNetV2-S, MaxViT-T, RegNetY-4GF
│   ├── lightweight_models.py    # MobileNetV3-Large, ShuffleNetV2
│   └── hybrid_models.py         # Hybrid CNN-Transformer
├── training/
│   ├── benchmark.py             # Main training entry (model selection, retrain, DDP)
│   └── train.py                 # Training loop, optimizer, scheduler, evaluation
├── utils/
│   ├── config.py                # Configuration loader
│   └── seed.py                  # Random seed & deterministic training setup
├── generate_table.py            # Convert result JSON to LaTeX table
├── results_to_csv.py            # Convert result JSON to CSV
└── output/                      # Auto-generated output directory
├── models/                  # Trained model weights
└── results/                 # Result JSON, CSV, and learning curves

---

## Environment Installation

### 1. Create Conda Environment

conda create -n obwx python=3.8 -y
conda activate obwx

### 2. Install PyTorch & TorchVision

Select the installation command matching your CUDA version.

For CUDA 11.8:
pip install torch==2.1.0 torchvision==0.16.0 --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)

For CUDA 12.1:
pip install torch==2.1.0 torchvision==0.16.0 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

### 3. Install Dependencies

pip install -r requirements.txt

Contents of requirements.txt:
albumentations==1.4.18
numpy
opencv-python
pandas
matplotlib
scikit-learn
tqdm
pyyaml

---

## Data Preparation

### Raw Data Structure

Organize raw character images in the following structure, where each subfolder corresponds to one character category:

data/obwx_raw/
├── category_1/
│   ├── img1.jpg
│   └── ...
├── category_2/
│   └── ...
└── ...

### Run Preprocessing

python data/preprocess.py

The preprocessing pipeline includes:

- Standardizes all images to white background with black characters
- Applies mild enhancement (contrast, sharpening) and background cleanup
- Stratified train/val/test split (70% / 15% / 15%); categories with fewer than 3 samples are fully assigned to the training set
- Offline augmentation for low-frequency training categories (<15 samples) up to 15 samples via mild geometric transformations
- No augmentation applied to validation and test sets

Output directory: data/obwx_processed/ (contains train/, val/, test/ and class_mapping.json)

---

## Supported Models

| Category | Models |
| --- | --- |
| Classic CNNs | ResNet18, EfficientNet-B3, DenseNet121 |
| Modern CNNs | ConvNeXt-Tiny, EfficientNetV2-S, MaxViT-T, RegNetY-4GF |
| Vision Transformers | ViT-B/16, Swin Transformer |
| Lightweight CNNs | MobileNetV3-Large, ShuffleNetV2 |
| Custom Hybrid Model | Hybrid CNN-Transformer (CNN feature extractor + Transformer encoder) |

---
## Configuration

The main configuration file is config.yaml. Key fields are described below:


| Field | Description |
| --- | --- |
| data.raw_root | Path to raw image dataset. Default: data/obwx_raw/ |
| data.processed_root | Path to preprocessed dataset. Default: data/obwx_processed/ (supports /dev/shm for faster I/O) |
| training.batch_size | Global training batch size (can be overridden per model) |
| training.epochs | Total number of training epochs. Default: 80 |
| training.num_workers | Number of DataLoader worker threads (automatically adjusted based on /dev/shm usage) |
| training.lr | Base learning rate (model-specific settings are defined in benchmark.py) |
| output.model_save_path | Directory to save trained model weights |
| output.results_path | Directory to save result JSON, CSV, and curve plots |

Model-specific settings including optimizer, scheduler, and freeze strategy are defined in the MODELS_CONFIG dictionary inside training/benchmark.py.
## Training

### List All Available Models

python training/benchmark.py --list

### Single GPU Training

Train a single model:
CUDA_VISIBLE_DEVICES=0 python training/benchmark.py --models ResNet18 --retrain

Train multiple models sequentially:
CUDA_VISIBLE_DEVICES=0 python training/benchmark.py --models ResNet18 DenseNet121 --retrain

- --retrain: Forces retraining and overwrites existing weight files.
- Without --retrain, models with existing best_*.pth checkpoints will be skipped.

### Multi-GPU DDP Training

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 training/benchmark.py --models ViT-B/16 --retrain

### Deterministic Training

Set the environment variable before launching to ensure reproducible results:
export CUBLAS_WORKSPACE_CONFIG=:4096:8

Or inline with the command:
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 python training/benchmark.py --models ResNet18 --retrain

---

## Result Output

After training completes, results are automatically saved to output/results/:

- result_<model_name>.json: Detailed metrics including test accuracy, validation accuracy, precision, recall, F1-score, and full training curves
- benchmark_summary.csv: Aggregated performance summary table for all trained models
- validation_curves.png: Comparison plot of validation accuracy curves across models

