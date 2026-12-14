#!/bin/bash
set -euo pipefail

# Create stratified train/val/test JSONL splits from synthesized rationales

echo "=== ERA: Stratified Dataset Splitting ==="

python -m src.data.dataset \
    --input_path data/synthesized/all_with_rationales.jsonl \
    --output_dir data/synthesized \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --seed 42

echo "Dataset split complete."
