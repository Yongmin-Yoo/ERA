"""
Evaluation Metrics Module.

Computes Accuracy, Macro-F1, and Matthews Correlation Coefficient (MCC)
as defined in Section 6.1.1.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)


LABEL_TO_INT = {
    "Class 1 (Low Value)": 0,
    "Class 2 (Medium Value)": 1,
    "Class 3 (High Value)": 2,
}


def evaluate_predictions(predictions_path, print_report: bool = True) -> dict:
    """Evaluate model predictions against ground truth.

    Args:
        predictions_path: Path to JSONL file with predictions
                          (must contain 'predicted_label' and 'ground_truth').
        print_report: Whether to print the full classification report.

    Returns:
        Dictionary with accuracy, macro_f1, and mcc scores.
    """
    predictions_path = Path(predictions_path)

    y_true = []
    y_pred = []
    failed = 0

    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            gt = record.get("ground_truth", "")
            pred = record.get("predicted_label", "")

            if gt not in LABEL_TO_INT:
                continue

            if pred not in LABEL_TO_INT:
                failed += 1
                y_pred.append(-1)
            else:
                y_pred.append(LABEL_TO_INT[pred])

            y_true.append(LABEL_TO_INT[gt])

    if not y_true:
        raise ValueError(
            f"No valid ground-truth samples found in {predictions_path}. "
            f"Expected 'ground_truth' values in {list(LABEL_TO_INT)}."
        )

    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    # Handle failed parses by assigning majority class
    if failed > 0:
        majority = int(np.bincount(y_true).argmax())
        y_pred[y_pred == -1] = majority
        print(f"Warning: {failed} predictions could not be parsed. Assigned to majority class.")

    # Compute metrics
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    results = {
        "accuracy": round(float(accuracy) * 100, 1),
        "macro_f1": round(float(macro_f1) * 100, 1),
        "mcc": round(float(mcc), 4),
        "total_samples": int(len(y_true)),
        "parse_failures": int(failed),
    }

    if print_report:
        print("=" * 60)
        print("ERA Evaluation Results")
        print("=" * 60)
        print(f"  Accuracy:  {results['accuracy']}%")
        print(f"  Macro-F1:  {results['macro_f1']}%")
        print(f"  MCC:       {results['mcc']}")
        print(f"  Samples:   {results['total_samples']}")
        print(f"  Parse failures: {results['parse_failures']}")
        print("-" * 60)
        print("\nClassification Report:")
        target_names = ["Class 1 (Low)", "Class 2 (Medium)", "Class 3 (High)"]
        print(
            classification_report(
                y_true,
                y_pred,
                labels=[0, 1, 2],
                target_names=target_names,
                zero_division=0,
            )
        )
        print("Confusion Matrix:")
        print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate ERA predictions")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predictions JSONL")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    args = parser.parse_args()
    metrics = evaluate_predictions(args.predictions)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to: {out_path}")
