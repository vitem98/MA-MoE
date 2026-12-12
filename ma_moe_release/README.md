# MA-MoE

PyTorch implementation of **Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities**. The default recipes implement Sections 2 and 3 of the manuscript for Pigeon, AV-FFIA and Kinetics-Sound. One model supports paired audio-video, audio-only and video-only inputs.

[中文说明](README_zh.md) · [Architecture and equations](docs/ARCHITECTURE.md) · [Data preparation](docs/DATA.md) · [Training and evaluation protocols](docs/PROTOCOLS.md)

## Install

Use Python 3.10 and matching PyTorch, torchvision and torchaudio wheels for your platform. From the project directory, install the dependencies and package.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Training initializes FastViT-T8 and MobileNetV2 from ImageNet weights through timm and torchvision. Make these weights available in the usual caches when working offline. Evaluation loads both encoders from the trained checkpoint.

## Prepare the data

Place one class name per line in `categories.txt`. Each split CSV uses `clip_id,audio_path,<class1>,<class2>,...` with binary targets in category order. Store extracted, ordered JPEG frames in `frames/<clip_id>/`. Relative WAV paths in the CSV resolve from the dataset root. Use `--set data.root=/path/to/prepared_dataset` to locate your dataset. The existing prepared directories are named `avmoe_4s`, `avmoe_avffia_uffia_split` and `avmoe_kinetics_sound`, respectively. [Sample CSV](examples/split.csv) · [Audio lookup and preprocessing](docs/DATA.md)

| Dataset | Main config | Required splits | Main metric | Selected checkpoint |
| --- | --- | --- | --- | --- |
| Pigeon | `configs/pigeon.yaml` | train, test | Macro mAP | `runs/pigeon/last.pt` |
| AV-FFIA | `configs/avffia.yaml` | train, val, test | Accuracy | `runs/avffia/best_av.pt` |
| Kinetics-Sound | `configs/kinetics_sound.yaml` | train, val, test | Accuracy | `runs/kinetics_sound/best_av.pt` |

## Train and evaluate

```bash
python train.py --config configs/pigeon.yaml --dry-run
python train.py --config configs/pigeon.yaml --set data.root=/path/to/avmoe_4s
python evaluate.py --checkpoint runs/pigeon/last.pt --data-root /path/to/avmoe_4s --output runs/pigeon/evaluation.json
```

```bash
python train.py --config configs/avffia.yaml --set data.root=/path/to/avmoe_avffia_uffia_split
python train.py --config configs/kinetics_sound.yaml --set data.root=/path/to/avmoe_kinetics_sound
```

The evaluator reports `av`, `audio` and `video` using the same checkpoint. The `summary` object gives the three main scores and their arithmetic mean as fractions. Multiply by 100 for percentages. Each training run saves its resolved config, class order, split hashes and selected epoch. Choose an empty output directory for a new run.

## Model and hyperparameters

Both encoders are fine-tuned. The model projects to 512 dimensions, adds residual adapters and position embeddings, and selects four of the 49 audio tokens for paired inputs. Each of two fusion blocks combines self-attention, one modality-selected expert and one probability-weighted general expert. After the second block, the model averages the fused tokens and classifies the pooled representation. A missing sensor can be passed as `None`, for example `model(None, frames, moe_available="video")`. [Equation-by-equation implementation](docs/ARCHITECTURE.md)

The three datasets use ten 224 × 224 frames and 16 kHz, 128-bin Mel audio with a 512-point FFT. During training each batch uses AV, audio-only and video-only inputs with probabilities 0.50, 0.25 and 0.25, respectively. The main recipes use AdamW, an initial learning rate of 0.0001, cosine annealing and batch size 32. Edit the shared [default hyperparameters](ma_moe/defaults.yaml), a dataset YAML, or override a key with `--set`.

The manuscript gives the depth of the expert MLP and approximate model size. This implementation sets its two hidden widths to 632. With a four-class head, the resulting model has 21,906,074 parameters and costs 5.839G FLOPs for a paired clip under the documented counting convention. Further choices, including the FFT hop, classification loss configuration and checkpoint selection, are documented in the [data](docs/DATA.md) and [training](docs/PROTOCOLS.md) notes.

## Ablations

[Full ablation results for Pigeon and AV-FFIA (CSV)](results/table3_reference.csv) · [Score provenance](docs/TABLE3_RECIPES.md)

The Pigeon and AV-FFIA configurations cover concatenation, self-attention, cross-attention, removal of modality experts, replacement of both expert groups by one shared FFN, removal of audio-token selection and K=2/4/8. Configurations for a dataset inherit the main training protocol. For example, keeping all audio tokens sets `model.top_k: null`. [Ablation YAMLs](configs/ablations)

```bash
python train.py --config configs/ablations/pigeon_topk2.yaml --set data.root=/path/to/avmoe_4s
python train.py --config configs/ablations/avffia_all_audio_tokens.yaml --set data.root=/path/to/avmoe_avffia_uffia_split
```

## Validation and historical weights

```bash
python -m unittest discover -s tests -v
```

The manuscript implementation has been checked against the equations and exercised on small real-data subsets from all three datasets. Full training scores for these recipes are pending. [Validation scope](docs/VALIDATION.md)

For existing conference weights, select the corresponding recipe under `configs/archive/`. For example, use `python evaluate.py --checkpoint /path/to/old_best_av.pt --config configs/archive/pigeon.yaml --data-root /path/to/avmoe_4s`. [Checkpoint reevaluation](docs/checkpoint_reevaluation.json) · [Historical model and protocols](docs/ARCHIVE_ARCHITECTURE.md)
