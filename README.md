<div align="center">

# ERA: Aligning Semantic Models with Revealed Economic Preference for Real-Time and Explainable Patent Valuation

[![IPM 2026](https://img.shields.io/badge/IPM%202026-Vol.%2063%2C%20Issue%207-007398?style=for-the-badge&logo=elsevier&logoColor=white)](https://doi.org/10.1016/j.ipm.2026.104898)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.ipm.2026.104898-007EC6?style=for-the-badge)](https://doi.org/10.1016/j.ipm.2026.104898)
[![arXiv](https://img.shields.io/badge/arXiv-2512.12869-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2512.12869)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-555555?style=for-the-badge)](LICENSE)

<br>

**Published in *Information Processing & Management* (Elsevier, Q1)**
<br>
<sub>Volume 63, Issue 7, Article 104898 · November 2026</sub>

<br>

**ERA** (*Economic Reasoning Alignment via Instruction Tuning*) aligns the semantic reasoning of Large Language Models with **revealed economic preferences** (EPO patent renewal behavior) to enable **real-time** and **explainable** patent valuation. Instead of relying on lagging bibliometric indicators such as forward citations, ERA uses renewal trajectories as an objective supervisory signal and generates structured four-step **Economic Chain-of-Thought** rationales.

[**Yongmin Yoo**](https://yongmin-yoo.github.io/), **Seungwoo Kim**, **Jingjiang Liu**

<br>

[**Journal Paper (DOI)**](https://doi.org/10.1016/j.ipm.2026.104898)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**arXiv Preprint**](https://arxiv.org/abs/2512.12869)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Architecture**](#architecture)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Main Results**](#main-results)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Quick Start**](#quick-start)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Citation**](#citation)

</div>

---

## Why ERA?

Traditional patent valuation depends on backward-looking citation counts that take years to accumulate, leaving newly filed patents difficult to assess. ERA bridges technical patent disclosures with revealed market willingness to pay progressive renewal fees, producing immediate and auditable valuations.

<table>
<tr>
<td width="25%" align="center">
<strong>Eco-Semantic Alignment</strong><br>
<sub>Aligns LLM semantic representations with empirical EPO renewal signals</sub>
</td>
<td width="25%" align="center">
<strong>Economic Chain-of-Thought</strong><br>
<sub>4-step rationale: Technical, Market, Exclusionary Scope, Valuation Synthesis</sub>
</td>
<td width="25%" align="center">
<strong>LoRA Instruction Tuning</strong><br>
<sub>Parameter-efficient adaptation of Llama-3-8B (&lt;0.1% trainable params)</sub>
</td>
<td width="25%" align="center">
<strong>Real-Time &amp; Auditable</strong><br>
<sub>Predicts value tiers from patent text alone without lagging citations</sub>
</td>
</tr>
</table>

> [!IMPORTANT]
> **Dataset and Checkpoint Availability:**
> - **EPO Patent Dataset:** The full dataset used in the paper is not redistributed due to EPO data terms of use. Construct your own JSONL corpus from publicly accessible patent databases following [`examples/sample_input.json`](examples/sample_input.json) and [`examples/sample_patents.jsonl`](examples/sample_patents.jsonl) (clearly labeled synthetic demo fixtures).
> - **Base Model &amp; Adapters:** Training and inference use `meta-llama/Meta-Llama-3-8B` via Hugging Face (requires `HF_TOKEN`). Fine-tuned LoRA adapters are not bundled in Git.

---

## Architecture

ERA trains a student LLM through four modular stages: renewal-based tier discretization, label-conditioned teacher rationale synthesis, instruction-masked LoRA fine-tuning, and deterministic output parsing.

```mermaid
flowchart LR
    Raw["Patent Disclosure and Renewal Record (Title, Abstract, Claims, IPC, Year)"]
    Disc["1. Label Discretizer (1-3: Low, 4-6: Medium, 7+: High)"]
    Synth["2. Teacher Synthesis via GPT-4 (4-Step Economic CoT)"]
    Split["3. Stratified Split (train, val, test JSONL)"]
    Train["4. LoRA Tuning on Llama-3-8B (Instruction-Masked Loss)"]
    Infer["5. Real-Time Valuation (Rationale and Final Assessment Tier)"]

    Raw --> Disc --> Synth --> Split --> Train --> Infer
```

### Value tier discretization (Pakes, 1986; EPO progressive fee structure)

| Value Tier | Label | EPO Renewals | Economic Interpretation |
|:--:|:--|:--:|:--|
| `1` | `Class 1 (Low Value)` | `1–3` | Early screening / fail-fast abandonment |
| `2` | `Class 2 (Medium Value)` | `4–6` | Standard commercialization cycle |
| `3` | `Class 3 (High Value)` | `7–20` | Strategic long-term competitive asset |

---

## Main results

Published results on the EPO patent evaluation test set (*Information Processing & Management*, 2026):

<table>
<tr>
<td width="25%" align="center">
<strong>Accuracy</strong><br>
<code>83.4%</code><br>
<sub>+7.3 pp over GPT-5-mini</sub>
</td>
<td width="25%" align="center">
<strong>Macro-F1</strong><br>
<code>79.6%</code><br>
<sub>+6.1 pp over GPT-5-mini</sub>
</td>
<td width="25%" align="center">
<strong>MCC</strong><br>
<code>0.79</code><br>
<sub>+0.14 over GPT-5-mini</sub>
</td>
<td width="25%" align="center">
<strong>Trainable Params</strong><br>
<code>&lt; 0.1%</code><br>
<sub>LoRA rank 16 on Llama-3-8B</sub>
</td>
</tr>
</table>

| Model | Accuracy (%) ↑ | Macro-F1 (%) ↑ | MCC ↑ |
|:--|--:|--:|--:|
| TF-IDF + Random Forest | 61.2 | 59.8 | 0.42 |
| Longformer | 74.8 | 73.2 | 0.62 |
| GPT-5-mini | 76.1 | 73.5 | 0.65 |
| **ERA (Ours)** | **83.4** | **79.6** | **0.79** |

---

## Quick start

### Installation

~~~bash
git clone https://github.com/Yongmin-Yoo/ERA.git
cd ERA
pip install -r requirements.txt
~~~

#### Hardware and software requirements

- Python >= 3.10, PyTorch >= 2.1.0, CUDA >= 12.0 (for GPU training and inference)
- At least 24 GB GPU VRAM (40 GB+ VRAM recommended for 4096-token LoRA training, e.g., A100/H100)
- Environment variables (see [`.env.example`](.env.example)): `OPENAI_API_KEY` (for teacher rationale synthesis) and `HF_TOKEN` (for Meta-Llama-3-8B)

### 1. Data preparation and label discretization

Format raw patent records as JSONL matching [`examples/sample_input.json`](examples/sample_input.json):

~~~json
{
  "id": "EPXXXXXXX",
  "title": "Patent title",
  "abstract": "Patent abstract text...",
  "claims": "1. Independent claim text...",
  "ipc_section": "H",
  "filing_year": 2016,
  "renewal_count": 9,
  "label": "Class 3 (High Value)"
}
~~~

Convert renewal counts to canonical value tiers programmatically:

~~~python
from src.data.label_discretizer import LabelDiscretizer

discretizer = LabelDiscretizer()
tier = discretizer.discretize(renewal_count=9)  # 3
label = discretizer.get_label_text(tier)        # "Class 3 (High Value)"
~~~

### 2. Teacher-guided rationale synthesis

Generate four-step Economic Chain-of-Thought rationales (supports resume on existing output IDs):

~~~bash
export OPENAI_API_KEY="sk-..."
bash scripts/run_synthesis.sh
~~~

Or via Python API:

~~~python
from src.synthesis.teacher_synthesis import TeacherSynthesizer

synthesizer = TeacherSynthesizer()  # reads OPENAI_API_KEY from environment
synthesizer.synthesize_batch(
    input_path="data/raw/labeled_patents.jsonl",
    output_path="data/synthesized/all_with_rationales.jsonl",
)
~~~

### 3. Stratified train / validation / test split

~~~bash
bash scripts/run_split.sh
~~~

This creates `data/synthesized/train.jsonl`, `val.jsonl`, and `test.jsonl` (80% / 10% / 10% stratified by class label).

### 4. LoRA instruction tuning

Fine-tune `meta-llama/Meta-Llama-3-8B` with instruction masking (loss computed strictly on rationale + final assessment + EOS tokens):

~~~bash
bash scripts/run_train.sh
~~~

### 5. Inference and evaluation

Run batch inference and compute Accuracy, Macro-F1, and MCC:

~~~bash
bash scripts/run_inference.sh
~~~

Or run single-patent inference from Python:

~~~python
from src.inference.predict import ERAPredictor

predictor = ERAPredictor(
    base_model_name="meta-llama/Meta-Llama-3-8B",
    adapter_path="checkpoints/era/final",
)

patent = {
    "title": "Solid-state electrolyte composition",
    "abstract": "...",
    "claims": "1. A solid-state electrolyte layer comprising...",
    "ipc_section": "H",
    "filing_year": 2016,
}

result = predictor.predict(patent)
print(result["rationale"])
print(result["predicted_label"])
~~~

### Running offline verification tests

~~~bash
pytest -v
~~~

---

## Configuration

Hyperparameters and dataset paths are centralized in [`configs/default.yaml`](configs/default.yaml):

| Parameter | Value | Description |
|:--|--:|:--|
| `training.model_name` | `meta-llama/Meta-Llama-3-8B` | Student backbone LLM |
| `training.lora.rank` / `alpha` | `16` / `32` | LoRA rank and scaling factor |
| `training.lora.target_modules` | `q_proj, k_proj, v_proj, o_proj` | Adapted attention projections |
| `training.learning_rate` | `2.0e-4` | AdamW initial learning rate |
| `training.lr_scheduler` / `warmup_ratio` | `cosine` / `0.03` | LR schedule and warmup |
| `training.num_epochs` | `3` | Fine-tuning epochs |
| `data.max_seq_length` | `4096` | Maximum token sequence length |

---

## Repository structure

~~~text
ERA/
├── configs/
│   └── default.yaml                      Hyperparameters and data/output paths
├── examples/
│   ├── sample_input.json                 Single-patent synthetic demo input
│   └── sample_patents.jsonl              3-class synthetic demo JSONL with rationales
├── scripts/
│   ├── run_synthesis.sh                  Step 1: GPT-4 Economic CoT rationale synthesis
│   ├── run_split.sh                      Step 2: Stratified train/val/test split
│   ├── run_train.sh                      Step 3: LoRA instruction tuning
│   └── run_inference.sh                  Step 4: Batch inference and metrics evaluation
├── src/
│   ├── data/
│   │   ├── label_discretizer.py          Renewal count -> value tier discretization
│   │   └── dataset.py                    Instruction-formatted dataset & split CLI
│   ├── synthesis/
│   │   └── teacher_synthesis.py          Label-conditioned GPT-4 synthesis & CLI
│   ├── training/
│   │   ├── instruction_masking.py        Attention-mask-aware instruction loss collator
│   │   └── train.py                      LoRA fine-tuning pipeline & CLI
│   ├── inference/
│   │   └── predict.py                    Autoregressive generator, parser & CLI
│   └── evaluation/
│       └── metrics.py                    Accuracy, Macro-F1, MCC, confusion matrix
├── tests/                                Offline unit & pipeline smoke tests
├── .env.example                          API key / HF token template
├── .gitignore
├── LICENSE                               MIT License
├── pytest.ini
├── README.md
└── requirements.txt
~~~

---

## Paper

This repository is the official code implementation for:

> **ERA: Aligning Semantic Models with Revealed Economic Preference for Real-Time and Explainable Patent Valuation**
> Yongmin Yoo, Seungwoo Kim, and Jingjiang Liu.
> *Information Processing & Management*, Volume 63, Issue 7, Article 104898, November 2026.

| Resource | Link / Identifier |
|:--|:--|
| **Journal** | Information Processing & Management (Elsevier) |
| **Volume / Issue / Article** | Volume 63, Issue 7, Article 104898 (November 2026) |
| **DOI** | [`10.1016/j.ipm.2026.104898`](https://doi.org/10.1016/j.ipm.2026.104898) |
| **arXiv Preprint (ERA-IT)** | [https://arxiv.org/abs/2512.12869](https://arxiv.org/abs/2512.12869) |

---

## Citation

If you find this work or code useful in your research, please cite:

~~~bibtex
@article{yoo2026era,
  title     = {{ERA}: Aligning semantic models with revealed economic preference for real-time and explainable patent valuation},
  author    = {Yoo, Yongmin and Kim, Seungwoo and Liu, Jingjiang},
  journal   = {Information Processing \& Management},
  volume    = {63},
  number    = {7},
  pages     = {104898},
  month     = nov,
  year      = {2026},
  publisher = {Elsevier},
  doi       = {10.1016/j.ipm.2026.104898},
  url       = {https://doi.org/10.1016/j.ipm.2026.104898}
}
~~~

---

## License

This project is released under the [MIT License](LICENSE).

<div align="center">

**ERA · Economic Reasoning Alignment via Instruction Tuning**

[Journal Paper (DOI)](https://doi.org/10.1016/j.ipm.2026.104898)
&nbsp;•&nbsp;
[arXiv Preprint](https://arxiv.org/abs/2512.12869)
&nbsp;•&nbsp;
[Sample Input](examples/sample_input.json)
&nbsp;•&nbsp;
[MIT License](LICENSE)

</div>
