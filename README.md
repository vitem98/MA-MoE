# MA-MoE

**Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities**

*Under review at ICASSP.*

MA-MoE performs recognition from video alone, audio alone, or paired audio and video. When both inputs are available, the model uses the video to select the four most relevant audio tokens. When one modality is missing, the available tokens pass directly to the mixture-of-experts module.

## Architecture

![MA-MoE architecture showing the overall framework, visual-guided audio token selection, and modality-adaptive mixture-of-experts module](fig.png)

The audio token selector compares each projected audio token with a mean-pooled visual representation. Inside each mixture-of-experts block, the available modalities determine which modality expert runs (audio, video, or audio–video), while a learned router selects a general expert for each token.
