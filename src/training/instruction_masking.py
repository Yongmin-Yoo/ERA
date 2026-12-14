"""
Instruction Masking Module.

Implements the custom data collator that applies instruction masking
(Section 5.4). The loss is computed exclusively on the rationale and
value tier tokens, forcing the model to learn the conditional probability
distribution for economic reasoning rather than memorizing input text.
"""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class InstructionMaskingCollator:
    """Data collator that applies instruction masking for causal LM training.

    Loss is calculated only on output tokens (rationale + label),
    with input tokens (instruction + document) masked with -100.

    Args:
        tokenizer: The tokenizer used for encoding.
        max_length: Maximum sequence length for padding.
    """

    tokenizer: PreTrainedTokenizerBase
    max_length: int = 4096

    def __call__(self, features: list) -> dict:
        batch = {
            "input_ids": torch.stack([f["input_ids"] for f in features]),
            "attention_mask": torch.stack([f["attention_mask"] for f in features]),
            "labels": torch.stack([f["labels"] for f in features]),
        }

        # Mask padding positions via attention_mask (not pad_token_id) so target EOS loss
        # is preserved even when pad_token_id == eos_token_id (e.g., Llama-3).
        pad_mask = batch["attention_mask"] == 0
        batch["labels"][pad_mask] = -100

        return batch
