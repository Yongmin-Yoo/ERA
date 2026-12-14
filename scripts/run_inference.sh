#!/bin/bash
set -euo pipefail

# Run ERA Inference and Evaluation

echo "=== ERA: Inference ==="

python -m src.inference.predict \
    --base_model meta-llama/Meta-Llama-3-8B \
    --adapter_path checkpoints/era/final \
    --input_path data/synthesized/test.jsonl \
    --output_path outputs/predictions/test_predictions.jsonl \
    --max_new_tokens 512

echo ""
echo "=== ERA: Evaluation ==="

python -m src.evaluation.metrics \
    --predictions outputs/predictions/test_predictions.jsonl \
    --output outputs/predictions/metrics.json

echo "Done."
