"""Offline unit and integration tests for the ERA framework."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.data.dataset import ERADataset, create_data_splits
from src.data.label_discretizer import LabelDiscretizer
from src.evaluation.metrics import evaluate_predictions
from src.inference.predict import ERAPredictor
from src.synthesis.teacher_synthesis import TeacherSynthesizer
from src.training.instruction_masking import InstructionMaskingCollator
from src.training.train import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "examples" / "sample_input.json"
SAMPLE_JSONL = REPO_ROOT / "examples" / "sample_patents.jsonl"


class _DummyLlamaTokenizer:
    """Minimal word-level tokenizer mimicking Llama-3 (pad_token_id == eos_token_id)."""

    eos_token = "<|end_of_text|>"
    eos_token_id = 2
    pad_token = eos_token
    pad_token_id = eos_token_id

    def __call__(
        self,
        text: str,
        max_length: int = 128,
        truncation: bool = True,
        padding: str | bool = False,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del return_tensors
        # Keep eos_token as a distinct token ID even when attached to the previous word
        normalized = text.replace(self.eos_token, f" {self.eos_token} ")
        tokens = normalized.split()
        ids = [
            self.eos_token_id if tok == self.eos_token else (abs(hash(tok)) % 1000) + 10
            for tok in tokens
        ]
        if truncation:
            ids = ids[:max_length]
        attn = [1] * len(ids)
        if padding == "max_length" and len(ids) < max_length:
            pad_n = max_length - len(ids)
            ids = ids + [self.pad_token_id] * pad_n
            attn = attn + [0] * pad_n
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([attn], dtype=torch.long),
        }


class _FakeOpenAIClient:
    """Mock OpenAI client returning deterministic 4-step Economic CoT rationales."""

    def __init__(self) -> None:
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        del kwargs
        self.calls += 1
        msg = SimpleNamespace(
            content=(
                "1. Technical Identification: Core novelty.\n"
                "2. Market Application Analysis: Strong industrial demand.\n"
                "3. Exclusionary Scope Interpretation: Broad independent claims.\n"
                "4. Valuation Synthesis: Supports observed renewal tier."
            )
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_label_discretizer_boundaries() -> None:
    disc = LabelDiscretizer()
    assert disc.discretize(1) == 1
    assert disc.discretize(3) == 1
    assert disc.discretize(4) == 2
    assert disc.discretize(6) == 2
    assert disc.discretize(7) == 3
    assert disc.discretize(20) == 3
    assert disc.discretize(0) is None
    assert disc.discretize(25) is None
    assert disc.get_label_text(3) == "Class 3 (High Value)"


def test_dataset_and_collator_preserve_eos_loss_when_pad_equals_eos() -> None:
    """Regression test: target EOS token must NOT be masked to -100 when pad_id == eos_id."""
    tok = _DummyLlamaTokenizer()
    ds = ERADataset(data_path=SAMPLE_JSONL, tokenizer=tok, max_length=512, mode="train")
    assert len(ds) == 3

    item0 = ds[0]
    collator = InstructionMaskingCollator(tokenizer=tok, max_length=512)
    batch = collator([item0, ds[1]])

    for row_idx in range(2):
        input_ids = batch["input_ids"][row_idx]
        attn = batch["attention_mask"][row_idx]
        labels = batch["labels"][row_idx]

        # Ensure padding actually occurred and all padded positions are masked
        assert (attn == 0).sum().item() > 0
        assert torch.all(labels[attn == 0] == -100)

        # Last active token must be the EOS token and must NOT be masked to -100
        active_len = int(attn.sum().item())
        assert input_ids[active_len - 1].item() == tok.eos_token_id
        assert labels[active_len - 1].item() == tok.eos_token_id

        # Instruction prefix must be masked (-100) while response tokens have valid labels
        assert labels[0].item() == -100
        assert (labels != -100).sum().item() > 5


def test_create_data_splits_and_cli(tmp_path: Path) -> None:
    # Create 30 balanced synthetic records (10 per class)
    src_records = [json.loads(line) for line in SAMPLE_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    full_path = tmp_path / "all.jsonl"
    with full_path.open("w", encoding="utf-8") as f:
        for i in range(10):
            for rec in src_records:
                copy_rec = dict(rec)
                copy_rec["id"] = f"{rec['id']}_{i}"
                f.write(json.dumps(copy_rec) + "\n")

    split_dir = tmp_path / "splits"
    create_data_splits(full_path, split_dir, train_ratio=0.8, val_ratio=0.1, seed=42)

    train_n = len((split_dir / "train.jsonl").read_text(encoding="utf-8").splitlines())
    val_n = len((split_dir / "val.jsonl").read_text(encoding="utf-8").splitlines())
    test_n = len((split_dir / "test.jsonl").read_text(encoding="utf-8").splitlines())
    assert (train_n, val_n, test_n) == (24, 3, 3)


def test_teacher_synthesizer_resume_and_missing_ids(tmp_path: Path) -> None:
    in_path = tmp_path / "raw.jsonl"
    out_path = tmp_path / "synth.jsonl"

    records = [
        {"id": "EP1", "title": "P1", "abstract": "A1", "claims": "C1", "label": "Class 1 (Low Value)"},
        {"title": "P2 no id", "abstract": "A2", "claims": "C2", "label": "Class 2 (Medium Value)"},
        {"title": "P3 no id", "abstract": "A3", "claims": "C3", "label": "Class 3 (High Value)"},
    ]
    with in_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    fake_client = _FakeOpenAIClient()
    synth = TeacherSynthesizer(client=fake_client)
    synth.synthesize_batch(in_path, out_path, batch_size=2, delay=0.0)

    assert fake_client.calls == 3
    lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert all("rationale" in row for row in lines)

    # Re-running should skip EP1 (already processed) without skipping id-less items erroneously
    fake_client2 = _FakeOpenAIClient()
    synth2 = TeacherSynthesizer(client=fake_client2)
    synth2.synthesize_batch(in_path, out_path, batch_size=2, delay=0.0)
    assert fake_client2.calls == 2


def test_parse_output_variants() -> None:
    p1 = ERAPredictor.parse_output(
        "1. Technical...\n4. Valuation...\n\nFinal Assessment: Class 3 (High Value)"
    )
    assert p1["predicted_label"] == "Class 3 (High Value)"
    assert "1. Technical" in p1["rationale"]

    p2 = ERAPredictor.parse_output(
        "Analysis complete.\n**Final Assessment:** Class 2 (Medium Value)"
    )
    assert p2["predicted_label"] == "Class 2 (Medium Value)"

    p3 = ERAPredictor.parse_output("This patent clearly falls in Class 1 (Low Value).")
    assert p3["predicted_label"] == "Class 1 (Low Value)"

    p4 = ERAPredictor.parse_output("Unstructured output with no tier.")
    assert p4["predicted_label"] is None


def test_evaluate_predictions_partial_classes_and_parse_failures(tmp_path: Path) -> None:
    pred_path = tmp_path / "preds.jsonl"
    rows = [
        {"id": "1", "ground_truth": "Class 3 (High Value)", "predicted_label": "Class 3 (High Value)"},
        {"id": "2", "ground_truth": "Class 3 (High Value)", "predicted_label": None},
        {"id": "3", "ground_truth": "Class 1 (Low Value)", "predicted_label": "Class 1 (Low Value)"},
    ]
    with pred_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    # Partial classes (no Class 2) must not raise ValueError
    res = evaluate_predictions(pred_path, print_report=True)
    assert res["total_samples"] == 3
    assert res["parse_failures"] == 1
    assert res["accuracy"] == pytest.approx(100.0)


def test_repo_hygiene_config_and_module_clis() -> None:
    assert (REPO_ROOT / "LICENSE").exists()
    assert SAMPLE_JSON.exists()
    assert SAMPLE_JSONL.exists()

    cfg = load_config(str(REPO_ROOT / "configs" / "default.yaml"))
    assert cfg["training"]["lora"]["rank"] == 16
    assert cfg["data"]["train_path"] == "data/synthesized/train.jsonl"

    # Verify all CLI entrypoints respond cleanly to --help
    for mod in (
        "src.data.dataset",
        "src.synthesis.teacher_synthesis",
        "src.training.train",
        "src.inference.predict",
        "src.evaluation.metrics",
    ):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mod} --help failed: {proc.stderr}"
