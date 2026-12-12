# MA-MoE

**Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities**

*Under review at ICASSP.*

[Paper (PDF)](MA_MoE_ICASSP2027_v2.pdf) · [Installation, training and evaluation](ma_moe_release/README.md) · [中文说明](ma_moe_release/README_zh.md)

MA-MoE performs recognition from video alone, audio alone, or paired audio and video. When both inputs are available, the model uses the video to select the four most relevant audio tokens. When one modality is missing, the available tokens pass directly to the mixture-of-experts module.

## Architecture

![MA-MoE architecture showing the overall framework, visual-guided audio token selection, and modality-adaptive mixture-of-experts module](fig.png)

## Pigeon dataset

![Pigeon recordings in daylight, nighttime color and nighttime infrared](overview.jpg)

## Ablation results

Pigeon scores are macro mAP (%) and AV-FFIA scores are accuracy (%). AV, A and V denote paired, audio-only and video-only inputs. [Results (CSV)](ma_moe_release/results/table3_reference.csv) · [Score sources](ma_moe_release/docs/TABLE3_RECIPES.md)

| Configuration | Pigeon AV | Pigeon A | Pigeon V | AV-FFIA AV | AV-FFIA A | AV-FFIA V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Concat | 79.51 | 30.23 | 80.49 | 92.04 | 77.36 | 90.57 |
| Self-attention | 78.90 | 30.36 | 79.72 | 92.79 | 80.75 | 91.86 |
| Cross-attention | 82.32 | 33.49 | 82.02 | 92.86 | 72.89 | 91.93 |
| w/o modality experts | 81.62 | 33.63 | 81.50 | 93.96 | 78.64 | 91.43 |
| w/o both expert groups | 80.33 | 32.68 | 80.45 | 93.07 | 76.25 | 91.96 |
| w/o audio token selection | 80.49 | 31.81 | 80.42 | 92.93 | 82.79 | 90.14 |
| Full MA-MoE | 85.12 | 32.67 | 83.17 | 94.29 | 85.21 | 92.93 |
