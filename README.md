# MA-MoE

The final MA-MoE classifier takes paired audio and video, audio alone, or video alone. Install the package from the repository root with Python 3.10.

```bash
python -m pip install .
```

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
```

The example uses random inputs and weights. For predictions, load a trained MA-MoE state dictionary with `model.load_state_dict(state_dict)` and supply standardized log-Mel spectrograms and ImageNet-normalized RGB frames. Each call returns logits of shape `(batch, num_classes)`.

![MA-MoE architecture showing the overall framework, visual-guided audio token selection, and modality-adaptive mixture-of-experts module](fig.png)

![Pigeon recordings in daylight, nighttime color and nighttime infrared](overview.jpg)
