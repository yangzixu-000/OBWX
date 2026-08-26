# README.md
# OBWX: Training and Evaluation Code

Code for training and evaluating deep learning models on the OBWX dataset.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Preprocess data (put raw data in ./data/obwx_raw/)
python data/preprocess.py

# Run benchmark
python training/benchmark.py

# Train specific models
python training/benchmark.py --models ResNet18 DenseNet121

# List all models
python training/benchmark.py --list