# Historical checkpoint architecture

The models under `configs/archive/` implement the archived experiments for *Modality-Adaptive Mixture-of-Experts for Robust Audio-Visual Recognition with Missing Modalities*. The choices below specify details needed to reconstruct a checkpoint from the method in Sections 2.1–2.4. The Python class retains its historical name `MATMoE`. [Model implementation](../ma_moe/model.py)

## Tokens and pooling

Both main models project each modality to 512 dimensions, apply a residual adapter and add learned positions as in Equation 1. For AV inputs, the selector averages video tokens, computes cosine similarity to every audio token and keeps the top four, as in Equations 2 and 3. In a single-modality forward pass the available encoder supplies its entire token sequence.

| Main configuration | Audio encoder output per clip | Audio tokens kept in AV mode | Final AV pooling |
| --- | ---: | ---: | --- |
| Pigeon | 49 spatial tokens from ImageNet MobileNetV2 | 4 of 49 | Mean over the 10 fused video tokens |
| AV-FFIA | 4 tokens from the U-FFIA waveform encoder | 4 of 4 | Mean over the full fused sequence |

For Pigeon, audio affects the pooled video representation through attention. For AV-FFIA the selector ranks all four audio tokens and passes their visual similarity to the expert router. With the default fish frontend, `top_k=4`, `top_k=8` and `top_k=null` all execute `topk(4)`. With identical parameters, a CPU check on the same fish AV input gave identical indices and a maximum absolute logit difference of 0 for K=4 versus all tokens. The sources for the reported fish ablation scores are documented in the [Table 3 records](TABLE3_RECIPES.md).

## Inference with one sensor

Call `model(None, images, moe_available="video")` for video-only inference and `model(audio_input, None, moe_available="audio")` for audio-only inference. The available tensor must have the shape expected by the configured encoder. In AV mode, both tensors are required. The optional diagnostic flag `encode_both=True` also requests both tensors. The command-line benchmark evaluator uses paired clips to report all three input conditions on the same split.

## Attention and experts

The checkpoint uses two pre-normalized residual blocks. The following equations give the operations for one main-model block. Here `D` is dropout, `X` is the input token sequence and `Z` is the normalized input to both expert groups.

```text
N = LN1(X)
S = X + D(MHA(N, N, N))
Z = LN2(S)
Y = S + D(modality_expert(Z) + weighted_general_expert(Z))
```

Equation 4 in the manuscript places layer normalization after the residual attention sum. The implementation normalizes the attention input and applies a second normalization before the experts. Equation 8 expresses the sum of the expert outputs. The block also adds the residual sequence S. Each checkpoint expert has two learned linear maps, 512 → 1024 → 512, with GELU and dropout. Section 2.3 describes the expert as a three-layer MLP.

The input mode chooses one of three modality experts for the entire sequence. The router for the other group consumes a concatenation of the normalized token, a learned seven-dimensional token-type embedding, a scalar correspondence score and two availability flags. The router input therefore has 522 dimensions at the default width. For AV inputs, audio tokens carry their cosine scores and video tokens carry a score of one. For unimodal inputs, the correspondence feature is one. Equation 6 abbreviates this input as the token representation. The highest-probability general expert out of three is evaluated and its output is multiplied by that probability as in Equation 7.

Equation 9 averages the load-balancing penalty over the fusion blocks. For each block the implementation multiplies the mean router probability and mean hard-assignment fraction for each expert, sums over the three general experts and multiplies by three. The training objective adds this term with weight 0.01 as in Equation 10. [Training implementation](../ma_moe/engine.py)

## Parameter and operation counts

The following counts use the released main recipes with their actual classification heads. All parameter elements were counted with `sum(p.numel() for p in model.parameters())`. The trainable column counts elements with `requires_grad=True`.

| Configuration | Output classes | All parameters | Trainable parameters |
| --- | ---: | ---: | ---: |
| Pigeon | 12 | 21,935,768 | 21,935,768 |
| AV-FFIA | 4 | 25,312,378 | 20,982,778 |

AV-FFIA includes the frozen waveform-frontend parameters. The 21.900M and 5.839G in Table 1 refer to the conference complexity comparison. The archived counting record (`official_baseline_flops_10frames.json`, row `MA-TMoE (ours)`) gives 21,931,656 parameters and 5,838,765,632 FLOPs with a four-class head, the ImageNet MobileNetV2 spectrogram encoder and FastViT-T8. The single AV input contains a 1 × 1 × 1024 × 128 spectrogram and 10 RGB frames at 224 × 224. The fvcore convention counts one multiply-accumulate as one FLOP. Attention matrix products are included. Unsupported elementwise and similar operations are excluded. The fish waveform frontend uses a different encoder and has its own parameter count above.
