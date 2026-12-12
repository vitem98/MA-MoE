# MA-MoE

The MA-MoE classifier accepts paired audio and video, audio alone, or video alone.

## Installation

Use Python 3.10 to install the package.

```bash
git clone https://github.com/vitem98/MA-MoE.git
cd MA-MoE
python -m pip install .
```

## Run the model

Save the following example as `demo.py`. It uses random inputs and weights to check all three input modes on CPU.

```python
import torch
from ma_moe import MATMoE

model = MATMoE(num_classes=4, pretrained=False).eval()
audio = torch.randn(1, 1, 1024, 128)       # batch, channel, time, Mel bins
frames = torch.randn(1, 10, 3, 224, 224)   # batch, frames, RGB, height, width

with torch.inference_mode():
    av_logits = model(audio, frames)
    audio_logits = model(audio, None, moe_available="audio")
    video_logits = model(None, frames, moe_available="video")

print(av_logits.shape, audio_logits.shape, video_logits.shape)
```

```bash
python demo.py
```

Each output has shape `torch.Size([1, 4])` for one sample and four classes.

For predictions with your own trained weights, set `num_classes` to the checkpoint's class count and insert these lines immediately after creating the model. Replace the random inputs with standardized log-Mel spectrograms and ImageNet-normalized RGB frames in the shapes shown above.

```python
checkpoint = torch.load("your_checkpoint.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint.get("model", checkpoint))
```

## Ablation results

Pigeon scores are macro mAP (%) and AV-FFIA scores are accuracy (%). AV, A and V denote paired, audio-only and video-only inputs.

| Configuration | Pigeon AV | Pigeon A | Pigeon V | AV-FFIA AV | AV-FFIA A | AV-FFIA V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Concat | 79.51 | 30.23 | 80.49 | 92.04 | 77.36 | 90.57 |
| Self-attention | 78.90 | 30.36 | 79.72 | 92.79 | 80.75 | 91.86 |
| Cross-attention | 82.32 | 33.49 | 82.02 | 92.86 | 72.89 | 91.93 |
| w/o modality experts | 81.62 | 33.63 | 81.50 | 93.96 | 78.64 | 91.43 |
| w/o both expert groups | 80.33 | 32.68 | 80.45 | 93.07 | 76.25 | 91.96 |
| w/o audio token selection | 80.49 | 31.81 | 80.42 | 92.93 | 82.79 | 90.14 |
| Full MA-MoE | 85.12 | 32.67 | 83.17 | 94.29 | 85.21 | 92.93 |

## MA-MoE model architecture

![MA-MoE architecture showing the overall framework, visual-guided audio token selection, and modality-adaptive mixture-of-experts module](fig.png)

## Examples from the Pigeon dataset

![Pigeon recordings in daylight, nighttime color and nighttime infrared](overview.jpg)
