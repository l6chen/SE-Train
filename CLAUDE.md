# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SEtrain is a training code template for DNN-based speech enhancement (SE) models. It provides a concise, modular framework for training, evaluating, and running inference on SE models. The default model is GTCRN (Grouped Temporal Convolutional Recurrent Network).

## Environment Setup

- **Conda env:** `setrain` (Python 3.10)
- **GPU:** NVIDIA GeForce RTX 2070 SUPER (8GB), CUDA 11.7 (driver 515.105.01)
- **PyTorch:** 1.11.0+cu113
- **Activate:** `conda activate setrain`

## Commands

```bash
# Training (single GPU)
conda run -n setrain python train.py -D 0

# Training (multi-GPU)
conda run -n setrain python train.py -D 0,1

# Training with custom config
conda run -n setrain python train.py -C configs/cfg_train.yaml -D 0

# Inference
conda run -n setrain python infer.py -C configs/cfg_infer.yaml

# Evaluation
conda run -n setrain python evaluate.py
```

## Architecture

- **`train.py`** — Main training script with `Trainer` class. Supports single-GPU and DDP multi-GPU via `torch.multiprocessing.spawn`. Uses `argparse` for `-C` (config) and `-D` (device index).
- **`models/`** — Model definitions. Default: `gtcrn_end2end.py` (GTCRN model).
- **`dataloader.py`** — `DNS3Dataset` class. Loads noisy/clean wav pairs from directories. Noisy path has `noisy` in name; clean is found by replacing `noisy` → `clean` in path. Data paths are hardcoded as module-level constants (`NOISY_DATABASE_TRAIN`, `NOISY_DATABASE_VALID`).
- **`loss_factory.py`** — Loss functions: `HybridLoss` (default, combines compressed STFT RI loss + magnitude loss + SI-SNR), `STFTLoss`, `MultiResolutionSTFTLoss`.
- **`scheduler.py`** — `LinearWarmupCosineAnnealingLR` learning rate scheduler.
- **`distributed_utils.py`** — DDP utility (`reduce_value`).
- **`configs/`** — YAML configs for training (`cfg_train.yaml`) and inference (`cfg_infer.yaml`). Uses OmegaConf with `${}` variable interpolation.
- **`DNSMOS/`** — Pre-trained DNSMOS checkpoints for evaluation.
- **`evaluation/`** — Metric scripts (PESQ, STOI, etc.).
- **`prepare_datasets/`** — Scripts for generating DNS3 training data from clean speech, noise, and RIR files.

## Key Config (cfg_train.yaml)

- `network_config`: FFT parameters (n_fft=512, hop_len=256, win_len=512)
- `DDP.world_size`: Number of GPUs for distributed training
- `trainer.exp_path`: Output directory for checkpoints, logs, and samples
- `train_dataset.num_data_tot` / `num_data_per_epoch`: Dataset sampling controls
- `scheduler.update_interval`: `step` or `epoch`

## Notes

- The `train.py` import was changed from `dataloader_dns3` to `dataloader` (original repo file name mismatch).
- `dataloader.py` data paths were changed from the author's `/data/ssd0/...` to local paths.
- `setuptools` must be version <70 (pkg_resources required by librosa).
