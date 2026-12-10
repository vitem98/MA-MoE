# MA-MoE

**Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities**

*Under review at ICASSP.*

MA-MoE performs recognition from video alone, audio alone, or paired audio and video. When both inputs are available, the model uses the video to select the four most relevant audio tokens. When one modality is missing, the available tokens pass directly to the mixture-of-experts module.

## Architecture

```mermaid
flowchart TD
    video["Video frames"] --> ve["Video encoder"]
    audio["Mel spectrogram"] --> ae["Audio encoder"]
    ve --> mod{"Available modalities after modality dropout"}
    ae --> mod
    mod -->|Video only| vt["Video tokens"]
    mod -->|Audio only| at["Audio tokens"]
    mod -->|Both| select["Concatenate video tokens with the top 4 audio tokens selected by cosine similarity"]
    vt --> attn["Multi-head self-attention, residual addition and layer normalization"]
    at --> attn
    select --> attn
    attn --> specific["Expert for the available modality combination"]
    attn --> general["Token router selects one general expert"]
    specific --> sum["Add expert outputs"]
    general --> sum
    sum --> pred["Pooling and classification head"]
```

The audio token selector compares each projected audio token with a mean-pooled visual representation. Inside each mixture-of-experts block, the available modalities determine which modality expert runs (audio, video, or audio–video), while a learned router selects a general expert for each token.
