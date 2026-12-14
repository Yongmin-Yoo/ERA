"""
ERA Training Module.

Fine-tunes the Student LLM (Llama-3-8B) using LoRA with the synthesized
Economic Chain-of-Thought dataset. Implements the optimization objective
with instruction masking (Section 5.4).
"""

import inspect
from pathlib import Path
from typing import Optional

import torch
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)

from src.data.dataset import ERADataset
from src.training.instruction_masking import InstructionMaskingCollator


def load_config(config_path: str = "configs/default.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_era(
    config_path: str = "configs/default.yaml",
    train_path: Optional[str] = None,
    val_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> None:
    """Main training function for the ERA framework.

    Implements:
        1. Model loading
        2. LoRA configuration and injection
        3. Dataset preparation with instruction formatting
        4. Training with instruction masking loss

    Args:
        config_path: Path to the configuration YAML file.
        train_path: Optional override for training JSONL path.
        val_path: Optional override for validation JSONL path.
        output_dir: Optional override for checkpoint output directory.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    config = load_config(config_path)
    training_cfg = config["training"]
    data_cfg = config["data"]

    resolved_train_path = train_path or data_cfg.get("train_path", "data/synthesized/train.jsonl")
    resolved_val_path = val_path or data_cfg.get("val_path", "data/synthesized/val.jsonl")
    resolved_output_dir = Path(output_dir or training_cfg["output_dir"])

    # --- 1. Load Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(
        training_cfg["model_name"],
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # --- 2. Load Base Model ---
    model = AutoModelForCausalLM.from_pretrained(
        training_cfg["model_name"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # --- 3. Apply LoRA ---
    lora_cfg = training_cfg["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg["rank"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # --- 4. Load Datasets ---
    train_dataset = ERADataset(
        data_path=resolved_train_path,
        tokenizer=tokenizer,
        max_length=data_cfg["max_seq_length"],
        mode="train",
    )
    val_dataset = ERADataset(
        data_path=resolved_val_path,
        tokenizer=tokenizer,
        max_length=data_cfg["max_seq_length"],
        mode="train",
    )

    # --- 5. Data Collator ---
    collator = InstructionMaskingCollator(
        tokenizer=tokenizer,
        max_length=data_cfg["max_seq_length"],
    )

    # --- 6. Training Arguments ---
    ta_kwargs = dict(
        output_dir=str(resolved_output_dir),
        num_train_epochs=training_cfg["num_epochs"],
        per_device_train_batch_size=training_cfg["per_device_batch_size"],
        per_device_eval_batch_size=training_cfg["per_device_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        warmup_ratio=training_cfg["warmup_ratio"],
        lr_scheduler_type=training_cfg["lr_scheduler"],
        max_grad_norm=training_cfg["max_grad_norm"],
        bf16=True,
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        logging_steps=10,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "steps"
    else:
        ta_kwargs["evaluation_strategy"] = "steps"
    training_args = TrainingArguments(**ta_kwargs)

    # --- 7. Initialize Trainer ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    # --- 8. Train ---
    print("=" * 60)
    print("Starting ERA Training")
    print(f"  Model: {training_cfg['model_name']}")
    print(f"  LoRA rank: {lora_cfg['rank']}, alpha: {lora_cfg['alpha']}")
    print(f"  Learning rate: {training_cfg['learning_rate']}")
    print(f"  Epochs: {training_cfg['num_epochs']}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print("=" * 60)

    trainer.train()

    # --- 9. Save ---
    final_dir = resolved_output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Model saved to: {final_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train ERA framework")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument("--train_path", type=str, default=None, help="Override train JSONL path")
    parser.add_argument("--val_path", type=str, default=None, help="Override val JSONL path")
    parser.add_argument("--output_dir", type=str, default=None, help="Override checkpoint output dir")
    args = parser.parse_args()
    train_era(
        config_path=args.config,
        train_path=args.train_path,
        val_path=args.val_path,
        output_dir=args.output_dir,
    )
