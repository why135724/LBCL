# LBCL

**LBCL: LLM-Based Continual Learning for Brain-Computer Interfaces**

---

## Overview

**LBCL** is a continual learning framework for EEG-based brain-computer interfaces (BCIs) that adapts a frozen large language model (`Qwen2.5-1.5B-Instruct`) sequentially across subjects without replay or adapter routing. This repository provides the main-method implementation for **MI1**, **MI2**, **ERP1**, **ERP2**, and **SLEEP** (five-class sleep staging).

### Core Components

- **URBSS (Uncertainty-Representativeness Balanced Sample Selection):** Selects calibration trials by combining auxiliary-classifier prediction uncertainty and clustering-based representativeness.
- **EPC (EEG-Specific Prompt Construction):** Serializes aligned EEG features into structured text prompts with task instructions and candidate labels (two classes for MI/ERP; five for sleep).
- **O-MoSLoRA (Orthogonal Mixture of Subspaces in Low-Rank Adaptation):** Trains subject-specific Q/V LoRA adapters with two rank-space mixer matrices and QR-based orthogonal regularization against frozen historical adapters.

---

## Pipeline

| Stage | Description |
| :--- | :--- |
| **Feature Extraction & EA** | Split prefiltered epoched trials (`64% / 16% / 20%`), apply split-wise offline Euclidean Alignment (EA), and extract `CSP10` (MI) or `xDAWN → tangent space → PCA12` (ERP) features fitted on the candidate training pool. |
| **URBSS** | Select `floor(7/8 × n_c)` trials per subject from the candidate pool (`n_c` trials) using uncertainty and clustering diversity. |
| **Coordinate Alignment & EPC** | Sort MI features by standardized training class contrast; unify ERP signs by class contrast and sort by magnitude. Apply the fixed mapping to validation and test splits, then serialize features to 4 decimal places. |
| **O-MoSLoRA** | Train dedicated subject adapters for a fixed 15 epochs while keeping the LLM backbone and all previous adapters frozen. |

For sleep, the feature path is split-wise EA → channel-mean PSD → fixed 128-bin frequency pooling → rounded log10 power text → native five-class URBSS. No coordinate sorting or standardization is fitted for sleep.

---

## Repository Structure

```text
LBCL/
├── O_MoSLoRA_MI1.py          # MI1 entry script
├── O_MoSLoRA_MI2.py          # MI2 entry script
├── O_MoSLoRA_ERP1.py         # ERP1 entry script
├── O_MoSLoRA_ERP2.py         # ERP2 entry script
├── O_MoSLoRA_SLEEP.py        # Five-class sleep entry script
├── URBSS.py                  # Uncertainty-representativeness sample selection
├── lbcl/
│   ├── prepare.py            # MAT loading, splits, EA, features, and alignment
│   ├── omoslora.py           # Q/V adapters, mixers, and QR orthogonal regularization
│   ├── train.py              # Subject-incremental training loop
│   ├── evaluation.py         # Prompting, greedy generation, likelihood readout, and BCA
│   ├── data.py               # Manifest and split integrity validation
│   ├── protocol.py           # Dataset definitions and hyperparameters
│   ├── cli.py                # Shared CLI
│   ├── sleep_prepare.py      # Verified sleep exports, log-PSD128, native URBSS
│   ├── sleep_core.py         # Additive sleep adapters and frozen-history QR cache
│   ├── sleep_train.py        # Micro1/accum4 training and checkpoint replay
│   ├── sleep_evaluation.py   # Batch1 generation with raw-prefill class scores
│   └── metrics.py            # Subject-mean continual metrics
├── tests/
│   ├── test_contracts.py     # Dependency-free unit tests
│   ├── test_sleep_contracts.py # Five-class input, metric, and CLI checks
│   └── test_sleep_numerics.py  # Synthetic CPU numerical checks for sleep
├── tools/
│   └── check_code.py         # Syntax and packaging check
├── requirements.txt
└── README.md
```

---

## Datasets

The preparation scripts accept historical epoched `.mat` exports; MI/ERP require binary labels encoded as `0` and `1`. Sleep uses the original label coding described below:

| Dataset | Source | Expected Input Format |
| :--- | :--- | :--- |
| **MI1** | [BCI Competition IV, dataset 1](https://www.bbci.de/competition/iv/desc_1.html) | `A1.mat`–`A7.mat` (`x`: `59 × 300 × 200`; 7 fixed recordings) |
| **MI2** | [BCI Competition IV, dataset 2a](https://www.bbci.de/competition/iv/desc_2a.pdf) | Binary left/right-hand exports `A1.mat`–`A9.mat` (`x`: `22 × 750 × 144`) |
| **ERP1** | [EEG Signals from an RSVP Task](https://physionet.org/content/ltrsvp/1.0.0/) | `RSVP.mat` (`xAll`, `yAll`, `nTrials` for 11 entries) |
| **ERP2** | [BCI Challenge @ NER 2015](https://www.kaggle.com/c/inria-bci-challenge) | `s0.mat`–`s15.mat` (`x`: `channels × time × trials`) |
| **SLEEP** | [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) | Verified historical `A1.mat`–`A10.mat` (`X`: `epochs × 2 × 3000`, 100 Hz; `y`: original six-stage labels) |

### Sleep Input and Labels

The sleep implementation uses the **five-class, 128-bin log-PSD** setting (`SLEEP`). Output labels are `0=Wake`, `1=N1`, `2=N2`, `3=N3+N4`, `4=REM`.

Raw preparation expects original labels `0=N1, 1=N2, 2=N3, 3=N4, 4=Wake, 5=REM`, mapped using `[1, 2, 3, 3, 0, 4]`. Twelve verified movement epochs mislabelled as Wake in the historical exports are removed before splitting. Source-specific exclusions are applied only after all ten source-file SHA256 checks pass. Arbitrary public archives and differently generated MAT files are not accepted by this importer. Alternatively, use an accepted `SLEEP` feature directory with `manifest.json` and subject JSON files directly with `check`, `plan`, or `train`.

---

## Experimental Protocol

- **Splits:** For each subject, 20% of trials are held out for external testing (`stratified`, seed `0`), and the remaining 80% are split 80:20 into candidate training pool and validation (`seed 20261106`), yielding **64% / 16% / 20%** overall.
- **Alignment:** Offline transductive EA is applied independently within each split using unlabeled trials; supervised spatial/coordinate transforms are fitted on the candidate training pool.
- **Core Hyperparameters:**

| Setting | Value |
| :--- | :--- |
| Backbone | `Qwen2.5-1.5B-Instruct` (frozen, local directory) |
| Adaptation targets | `Q / V` projections in all 28 decoder layers |
| LoRA rank / alpha | `8 / 32` |
| Mixer matrices | `2` per adapter (identity-initialized) |
| Schedule | Fixed `15` epochs per subject |
| Optimizer | `AdamW` (`lr=1e-5`, `weight_decay=0.01`, `eps=1e-8`) |
| Effective batch / clip norm | `4 / 1.0` |
| Orthogonal loss weight | `0.1` (QR subspace overlap against historical adapters) |
| URBSS | `30` initial trials, MLP `128/64`, `10` epochs, `6` clusters, `beta=0.1` |
| Training seeds | `0, 1, 2, 3, 4` (5 repeated runs) |

### Sleep-Specific Settings

The shared Qwen backbone, rank/alpha, identity mixers, AdamW settings, fixed 15 epochs, and QR coefficient `0.1` also apply to sleep. Sleep retains its native numerical path:

| Setting | SLEEP |
| :--- | :--- |
| Subject order / classes | Natural order `A1`–`A10` / five classes |
| PSD | `periodogram`: 100 Hz, `nfft=3000`, boxcar window, constant detrending, one-sided density; mean across two EA-aligned channels |
| Pooling | Arithmetic mean in 128 equal-width intervals over 0–50 Hz, half-open except the final interval |
| Text | Round pooled PSD to `.4e`, apply `log10(max(PSD, 1e-12))`, then serialize to `.4e` again |
| Coordinates | Ascending frequency; no fitted permutation, standardization, or relative-power transform |
| URBSS | On serialized log-PSD128: class-complete initial 30, MLP `128/64/5`, 10 epochs, six clusters, beta `0.1`, selection seed `0`, subset fraction `7/8` |
| Context | `4096` tokens; reject overlength inputs without truncation |
| Training batch | Microbatch `1`, accumulate `4`; normalize the last partial batch by its actual size |
| Numerical path | BF16 backbone, FP32 adapters; native SDPA dispatch; no gradient checkpointing or clipping |
| History | Original additive adapter loop; cache only frozen historical QR bases |
| Evaluation | Batch `1`; greedy64 generation and class likelihood share the first raw generation logits |
| External test | After all training stages, replay each stage checkpoint and verify internal predictions before external scoring |

Sleep uses stratified random epoch splits within each recording (**not** held-out nights or chronological splits), and offline transductive EA is applied independently within each split. Class-complete initialization ensures all five stages are represented in the initial 30-sample seed set, so `7/8` denotes the final training-subset fraction. The importer expects prefiltered `.mat` exports and applies no additional temporal filtering.

Exact bitwise reproduction may vary slightly across PyTorch, Transformers, and CUDA versions.

---

## Quick Start

### 1. Install Dependencies

Install a CUDA-enabled PyTorch build matching your environment, then run:

```bash
python -m pip install -r requirements.txt
```

Download `Qwen2.5-1.5B-Instruct` (weights and tokenizer) to a local directory before training. Sleep requires a BF16-capable CUDA device and a Transformers version supporting `logits_to_keep` and generation `output_logits=True`.

### 2. Inspect Configuration

```bash
python O_MoSLoRA_MI1.py describe
python O_MoSLoRA_MI2.py describe
python O_MoSLoRA_ERP1.py describe
python O_MoSLoRA_ERP2.py describe
python O_MoSLoRA_SLEEP.py describe
```

### 3. Prepare and Verify Features

```bash
python O_MoSLoRA_MI1.py prepare --raw-dir /path/to/MI1 --output /path/to/features/MI1
python O_MoSLoRA_MI2.py prepare --raw-dir /path/to/MI2 --output /path/to/features/MI2
python O_MoSLoRA_ERP1.py prepare --raw-dir /path/to/RSVP --output /path/to/features/ERP1
python O_MoSLoRA_ERP2.py prepare --raw-dir /path/to/ERN --output /path/to/features/ERP2
python O_MoSLoRA_SLEEP.py prepare --raw-dir /path/to/SLEEP --output /path/to/features/SLEEP

# Validate a prepared feature directory
python O_MoSLoRA_MI1.py check --data-dir /path/to/features/MI1
python O_MoSLoRA_SLEEP.py check --data-dir /path/to/features/SLEEP
```

### 4. Train

Use `CUDA_VISIBLE_DEVICES` to select the GPU, and run `--seed 0` through `--seed 4` with separate output directories for repeated seeds:

```bash
python O_MoSLoRA_MI1.py train --data-dir /path/to/features/MI1 --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/MI1_seed0 --seed 0
python O_MoSLoRA_MI2.py train --data-dir /path/to/features/MI2 --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/MI2_seed0 --seed 0
python O_MoSLoRA_ERP1.py train --data-dir /path/to/features/ERP1 --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/ERP1_seed0 --seed 0
python O_MoSLoRA_ERP2.py train --data-dir /path/to/features/ERP2 --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/ERP2_seed0 --seed 0
python O_MoSLoRA_SLEEP.py train --data-dir /path/to/features/SLEEP --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/SLEEP_seed0 --seed 0
```

To generate a job config without starting training immediately, use `plan` followed by `run`:

```bash
python O_MoSLoRA_MI2.py plan --data-dir /path/to/features/MI2 --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/MI2_seed0 --seed 0
python O_MoSLoRA_MI2.py run --job /path/to/runs/MI2_seed0_job.json

# Sleep uses the same plan/run interface
python O_MoSLoRA_SLEEP.py plan --data-dir /path/to/features/SLEEP --model-dir /path/to/Qwen2.5-1.5B-Instruct --output /path/to/runs/SLEEP_seed0 --seed 0
python O_MoSLoRA_SLEEP.py run --job /path/to/runs/SLEEP_seed0_job.json
```

---

## Evaluation & Outputs

MI/ERP evaluate after each training stage. Sleep performs internal evaluation after each stage and replays every stage for external evaluation only after all training ends. Each stage evaluates all seen subjects:

- **Primary readout:** Greedy decoding (`max_new_tokens=64`, `repetition_penalty=1.0`). Invalid or conflicting outputs are scored as incorrect.
- **Secondary readout:** Next-token class-label likelihood, logged separately.
- **Metrics:** Balanced Classification Accuracy (**BCA**, 0–1 scale, equal weight per subject) and Backward Transfer (**BWT**, final minus initial BCA averaged over previously learned subjects). BWT is undefined (`null`) at stage 1.
- **Saved artifacts:** Stage adapters, per-stage predictions, `progress.json`, `summary.json` (containing `outer_matrix`, `inner_matrix`, `final_BCA`, and `BWT`), and `complete.json`.

---

## Testing

```bash
python -B -m unittest discover -s tests -v
python -B tools/check_code.py
```

---

## License

License to be added upon publication.
