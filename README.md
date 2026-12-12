# MA-MoE

PyTorch code for training and evaluating one classifier with audio, video, or both.

## Installation

Run from the repository root with Python 3.10.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

## Data preparation

Put one class name per line in `categories.txt`, split CSVs in `splits/`, and ordered JPEGs in `frames/<clip_id>/`. Each CSV row contains a clip ID, a WAV path and one binary label per class. Relative WAV paths resolve from the dataset root. [Example CSV](examples/split.csv) · [Example classes](examples/categories.txt)

| Dataset | Config | Splits | Checkpoint |
| --- | --- | --- | --- |
| Pigeon | `configs/pigeon.yaml` | train, test | `runs/pigeon/last.pt` |
| AV-FFIA | `configs/avffia.yaml` | train, val, test | `runs/avffia/best_av.pt` |
| Kinetics-Sound | `configs/kinetics_sound.yaml` | train, val, test | `runs/kinetics_sound/best_av.pt` |

## Training and evaluation

Replace `/path/to/pigeon` with your dataset root. The first command checks the configuration, the second trains the model, and the third evaluates its checkpoint on the test split.

```bash
python train.py --config configs/pigeon.yaml --dry-run
python train.py --config configs/pigeon.yaml --set data.root=/path/to/pigeon
python evaluate.py --checkpoint runs/pigeon/last.pt --data-root /path/to/pigeon --output runs/pigeon/evaluation.json
```

The output JSON contains `summary.av`, `summary.audio`, `summary.video` and their arithmetic mean, `summary.mean`, as fractions. For another run, set `output_dir` to an empty directory with `--set`. To run an ablation, pass its YAML to the same training command. [Ablation configs](configs/ablations) · [Default settings](ma_moe/defaults.yaml)

## Tests

```bash
python -m unittest discover -s tests -v
```

## Ablation results

Pigeon uses macro mAP (%) and AV-FFIA uses accuracy (%). AV, A and V denote paired, audio-only and video-only inputs. [CSV](results/table3_reference.csv) · [Score sources](docs/TABLE3_RECIPES.md)

| Configuration | Pigeon AV | Pigeon A | Pigeon V | AV-FFIA AV | AV-FFIA A | AV-FFIA V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Concat | 79.51 | 30.23 | 80.49 | 92.04 | 77.36 | 90.57 |
| Self-attention | 78.90 | 30.36 | 79.72 | 92.79 | 80.75 | 91.86 |
| Cross-attention | 82.32 | 33.49 | 82.02 | 92.86 | 72.89 | 91.93 |
| w/o modality experts | 81.62 | 33.63 | 81.50 | 93.96 | 78.64 | 91.43 |
| w/o both expert groups | 80.33 | 32.68 | 80.45 | 93.07 | 76.25 | 91.96 |
| w/o audio token selection | 80.49 | 31.81 | 80.42 | 92.93 | 82.79 | 90.14 |
| Full MA-MoE | 85.12 | 32.67 | 83.17 | 94.29 | 85.21 | 92.93 |

![MA-MoE architecture showing the overall framework, visual-guided audio token selection, and modality-adaptive mixture-of-experts module](fig.png)

![Pigeon recordings in daylight, nighttime color and nighttime infrared](overview.jpg)
