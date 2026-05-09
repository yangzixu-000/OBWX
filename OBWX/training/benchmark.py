import os
import json
import argparse
import torch
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import get_config
from utils.seed import set_seed
from data.dataset import get_dataloaders
from models import (
    ResNet18Classifier,
    EfficientNetB3Classifier,
    DenseNet121Classifier,
    ViTClassifier,
    SwinTransformerClassifier,
    ConvNeXtTinyClassifier,
    EfficientNetV2SClassifier,
    MaxViTClassifier,
    RegNetY4GFClassifier,
    MobileNetV3LargeClassifier,
    ShuffleNetV2Classifier,
    HybridCNNTransformerClassifier
)
from training.train import train_model

MODELS_CONFIG = {
    "ResNet18": {
        "class": ResNet18Classifier,
        "optimizer": {"type": "SGD", "lr": 0.01, "momentum": 0.9, "weight_decay": 1e-4},
        "scheduler": {"type": "StepLR", "step_size": 20, "gamma": 0.5, "per_batch": False}
    },
    "EfficientNet-B3": {
        "class": EfficientNetB3Classifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-6, "per_batch": False}
    },
    "DenseNet121": {
        "class": DenseNet121Classifier,
        "optimizer": {"type": "AdamW", "lr": 2e-4, "weight_decay": 8e-6},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-7, "per_batch": True}
    },
    "ViT-B/16": {
        "class": ViTClassifier,
        "optimizer": {"type": "AdamW", "lr": 5e-5, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 5, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "Swin Transformer": {
        "class": SwinTransformerClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "ConvNeXt-Tiny": {
        "class": ConvNeXtTinyClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "EfficientNetV2-S": {
        "class": EfficientNetV2SClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "MaxViT-T": {
        "class": MaxViTClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "RegNetY-4GF": {
        "class": RegNetY4GFClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "MobileNetV3-Large": {
        "class": MobileNetV3LargeClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "ShuffleNetV2": {
        "class": ShuffleNetV2Classifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "Hybrid-CNN-Transformer": {
        "class": HybridCNNTransformerClassifier,
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    }
}


def get_trained_models(config):
    trained = set()
    model_dir = config['output']['model_save_path']

    if os.path.exists(model_dir):
        for fname in os.listdir(model_dir):
            if fname.startswith('best_') and fname.endswith('.pth'):
                model_name = fname[5:-4].replace('_', '-')
                trained.add(model_name)

    return trained


def generate_report(results, config):
    if not results:
        return

    results_path = config['output']['results_path']
    results_sorted = sorted(results, key=lambda x: x['test_accuracy'], reverse=True)

    df = pd.DataFrame([{
        'Model': r['model_name'],
        'Test_Accuracy': f"{r['test_accuracy']:.2f}",
        'Best_Val_Accuracy': f"{r['best_val_accuracy']:.2f}",
        'Precision': f"{r['precision']:.4f}",
        'Recall': f"{r['recall']:.4f}",
        'F1_Score': f"{r['f1_score']:.4f}"
    } for r in results_sorted])

    df.to_csv(os.path.join(results_path, 'benchmark_summary.csv'), index=False)

    detailed = {
        'dataset': config['dataset']['name'],
        'dataset_version': config['dataset']['version'],
        'model_results': results,
        'training_config': config['training']
    }
    with open(os.path.join(results_path, 'detailed_results.json'), 'w') as f:
        json.dump(detailed, f, indent=2)

    print("\n" + "=" * 60)
    print("Model Ranking")
    print("=" * 60)
    for i, r in enumerate(results_sorted):
        print(f"{i + 1}. {r['model_name']}: {r['test_accuracy']:.2f}% (F1: {r['f1_score']:.4f})")

    plt.figure(figsize=(12, 8))
    for r in results:
        if r.get('val_accuracies'):
            plt.plot(r['val_accuracies'], label=r['model_name'], linewidth=2)

    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy (%)')
    plt.title(f'{config["dataset"]["name"]}: Validation Curves')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, 'validation_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nResults saved to: {results_path}")


def run_benchmark(models_to_run=None, skip_trained=True):
    print("=" * 60)
    print("OBWX Benchmark")
    print("=" * 60)

    config = get_config()
    set_seed(config['random_seed'])

    train_loader, val_loader, test_loader, num_classes = get_dataloaders(config)

    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}, Classes: {num_classes}, Epochs: {config['training']['epochs']}")
    print(f"Steps per epoch: {len(train_loader)}")

    all_models = list(MODELS_CONFIG.keys())

    if models_to_run:
        all_models = [m for m in all_models if m in models_to_run]

    if skip_trained:
        trained = get_trained_models(config)
        all_models = [m for m in all_models if m not in trained]

    if not all_models:
        print("All models already trained.")
        return

    print(f"\nModels to train ({len(all_models)}):")
    for m in all_models:
        print(f"  - {m}")

    results = []
    for model_name in tqdm(all_models, desc="Training"):
        cfg = MODELS_CONFIG[model_name]
        model = cfg["class"](num_classes).to(device)

        result = train_model(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            config=config,
            optimizer_config=cfg["optimizer"],
            scheduler_config=cfg.get("scheduler")
        )

        results.append(result)

        result_path = os.path.join(config['output']['results_path'],
                                   f"result_{model_name.replace('-', '_')}.json")
        with open(result_path, 'w') as f:
            json.dump(result, f, indent=2)

    if results:
        generate_report(results, config)

    print("\nBenchmark completed!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', help='Models to train')
    parser.add_argument('--retrain', action='store_true', help='Retrain all')
    parser.add_argument('--list', action='store_true', help='List models')

    args = parser.parse_args()

    if args.list:
        print("\nAvailable models:")
        for i, name in enumerate(MODELS_CONFIG.keys(), 1):
            print(f"  {i}. {name}")
        return

    run_benchmark(models_to_run=args.models, skip_trained=not args.retrain)


if __name__ == "__main__":
    main()