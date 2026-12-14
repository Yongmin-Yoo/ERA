#!/bin/bash
set -euo pipefail

# Run ERA LoRA Training
# Requires a GPU with >=24GB VRAM (40GB+ recommended for 4096-token sequences)

echo "=== ERA: LoRA Fine-tuning ==="

python -m src.training.train \
    --config configs/default.yaml

echo "Training complete."
