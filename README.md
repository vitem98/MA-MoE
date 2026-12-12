# MA-MoE

**Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities**

*Under review at ICASSP.*

[Paper (PDF)](MA_MoE_ICASSP2027_v2.pdf) · [Installation](#installation) · [Training and evaluation](#training-and-evaluation) · [中文说明](README_zh.md)

This PyTorch implementation uses one model for paired audio and video, audio alone, or video alone. The default configurations implement Sections 2 and 3 of the paper for Pigeon, AV-FFIA and Kinetics-Sound.

## Architecture

![MA-MoE architecture showing the overall framework, visual-guided audio token selection, and modality-adaptive mixture-of-experts module](fig.png)

FastViT-T8 and MobileNetV2 encode video and audio, respectively. The model projects each encoder's features to 512 dimensions, applies a residual adapter and adds position embeddings. For paired inputs, it uses the mean visual token to select four of the 49 audio tokens by cosine similarity. A single available modality passes all its tokens directly to fusion.

Each of two fusion blocks combines self-attention, a modality-specific expert and one probability-weighted general expert per token. The model averages the final tokens before classification. With expert hidden widths of 632 and a four-class head, this implementation has 21,906,074 parameters and uses 5.839G FLOPs per paired clip. [Architecture, equations and counting convention](docs/ARCHITECTURE.md)

## Pigeon dataset

![Pigeon recordings in daylight, nighttime color and nighttime infrared](overview.jpg)

## Ablation results

Pigeon scores are macro mAP (%) and AV-FFIA scores are accuracy (%). AV, A and V denote paired, audio-only and video-only inputs. [Results (CSV)](results/table3_reference.csv) · [Score sources](docs/TABLE3_RECIPES.md)

| Configuration | Pigeon AV | Pigeon A | Pigeon V | AV-FFIA AV | AV-FFIA A | AV-FFIA V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Concat | 79.51 | 30.23 | 80.49 | 92.04 | 77.36 | 90.57 |
| Self-attention | 78.90 | 30.36 | 79.72 | 92.79 | 80.75 | 91.86 |
| Cross-attention | 82.32 | 33.49 | 82.02 | 92.86 | 72.89 | 91.93 |
| w/o modality experts | 81.62 | 33.63 | 81.50 | 93.96 | 78.64 | 91.43 |
| w/o both expert groups | 80.33 | 32.68 | 80.45 | 93.07 | 76.25 | 91.96 |
| w/o audio token selection | 80.49 | 31.81 | 80.42 | 92.93 | 82.79 | 90.14 |
| Full MA-MoE | 85.12 | 32.67 | 83.17 | 94.29 | 85.21 | 92.93 |

## Installation

Use Python 3.10 with matching PyTorch, torchvision and torchaudio wheels for your platform. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Training fine-tunes both encoders from ImageNet weights supplied by timm and torchvision. Cache the weights before training offline. Evaluation loads both encoders from the trained checkpoint.

## Data preparation

Place one class name per line in `categories.txt`. Each split CSV uses `clip_id,audio_path,<class1>,<class2>,...` with binary targets in category order. Store ordered JPEG frames in `frames/<clip_id>/`. Relative WAV paths resolve from the dataset root. [Sample CSV](examples/split.csv) · [Data layout and audio preprocessing](docs/DATA.md)

| Dataset | Main config | Required splits | Main metric | Selected checkpoint |
| --- | --- | --- | --- | --- |
| Pigeon | `configs/pigeon.yaml` | train, test | Macro mAP | `runs/pigeon/last.pt` |
| AV-FFIA | `configs/avffia.yaml` | train, val, test | Accuracy | `runs/avffia/best_av.pt` |
| Kinetics-Sound | `configs/kinetics_sound.yaml` | train, val, test | Accuracy | `runs/kinetics_sound/best_av.pt` |

## Training and evaluation

```bash
python train.py --config configs/pigeon.yaml --dry-run
python train.py --config configs/pigeon.yaml --set data.root=/path/to/avmoe_4s
python evaluate.py --checkpoint runs/pigeon/last.pt --data-root /path/to/avmoe_4s --output runs/pigeon/evaluation.json
```

```bash
python train.py --config configs/avffia.yaml --set data.root=/path/to/avmoe_avffia_uffia_split
python train.py --config configs/kinetics_sound.yaml --set data.root=/path/to/avmoe_kinetics_sound
```

All three configurations use ten 224 × 224 frames and 16 kHz audio with 128 Mel bins and a 512-point FFT. Training samples paired, audio-only and video-only batches with probabilities 0.50, 0.25 and 0.25. It uses AdamW, an initial learning rate of 0.0001, cosine annealing and batch size 32. Override individual settings with `--set`. [Shared defaults](ma_moe/defaults.yaml) · [Training protocols](docs/PROTOCOLS.md)

Use an empty output directory for each run. Training saves the resolved configuration, class order, split hashes and selected epoch. The evaluator uses one checkpoint for all three modes. Its `summary` reports `av`, `audio`, `video` and their arithmetic mean as fractions. For video-only inference, call `model(None, frames, moe_available="video")`.

### Run an ablation

The Pigeon and AV-FFIA ablations inherit their dataset's training protocol. They cover the fusion and expert variants in the table, keeping all audio tokens (`model.top_k: null`) and selecting K=2/4/8 tokens. [Ablation configurations](configs/ablations)

```bash
python train.py --config configs/ablations/pigeon_topk2.yaml --set data.root=/path/to/avmoe_4s
python train.py --config configs/ablations/avffia_all_audio_tokens.yaml --set data.root=/path/to/avmoe_avffia_uffia_split
```

## Validation and historical weights

```bash
python -m unittest discover -s tests -v
```

The validation suite checks the manuscript equations, missing inputs, training and checkpoint reloads. The default configurations have also run on small real-data subsets of all three datasets. Full-dataset scores for these configurations are pending. [Validation scope](docs/VALIDATION.md)

For historical weights, pass the matching configuration from `configs/archive/` at evaluation time. [Checkpoint reevaluation](docs/checkpoint_reevaluation.json) · [Historical architecture](docs/ARCHIVE_ARCHITECTURE.md)

```bash
python evaluate.py --checkpoint /path/to/old_best_av.pt --config configs/archive/pigeon.yaml --data-root /path/to/avmoe_4s
```
