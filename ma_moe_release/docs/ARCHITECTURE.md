# Manuscript architecture

The public model class is `MATMoE`. Its default architecture is `paper`. The default recipes for all three datasets construct the same feature extractors, selector and fusion module. The classifier size follows the dataset's class list. [Model source](../ma_moe/model.py)

| Manuscript | Implementation in the main model |
| --- | --- |
| §2.1, Eq. 1 | FastViT-T8 produces one visual token per frame. A pretrained MobileNetV2 produces a 7 × 7 grid from a single-channel Mel spectrogram. Both encoders are fine-tuned. Each stream has a linear projection to 512 dimensions, a residual MLP adapter and learned position embeddings. |
| §2.2, Eqs. 2–3 | For a paired input, average the visual tokens, score each audio token by cosine similarity to that mean, gather the four highest-scoring audio features, and concatenate them after the visual sequence. The discrete gather propagates feature gradients to the retained tokens. A unimodal input keeps its entire available sequence. |
| §2.3, Eq. 4 | In each of two blocks, compute `H = LayerNorm(X + MultiHeadSelfAttention(X))`. |
| §2.3, Eqs. 5–8 | The sensor availability selects one of three modality experts. A separate router maps each 512-dimensional token in H to three probabilities. Run the highest-probability general expert for that token, multiply its output by its probability and add the modality-expert output. This sum is the next block's input. |
| §2.4, Eqs. 9–10 | At each block compute three times the sum, over general experts, of mean soft probability times hard assignment fraction. Average over blocks, multiply by the configured balancing coefficient, and add the classification loss. |
| §2.4, inference | Mean-pool the final sequence and apply a shared classifier. AV pools over 10 visual and 4 selected audio tokens. Call `model(None, frames, moe_available="video")` or `model(audio, None, moe_available="audio")` for a single available sensor. |

Each expert has three linear maps, with hidden widths of 632 and GELU activations. The manuscript supplies the number of layers, token dimension and aggregate model budget. The width of 632, 8 attention heads, adapter width of 256, router width of 128 and dropout of 0.1 are implementation choices.

For a network with four output classes, one 1024 × 128 spectrogram and ten 224 × 224 frames, the manuscript implementation has **21,906,074 parameters** and **5,838,547,008 FLOPs**. This uses the archived fvcore counting convention, which counts one multiply-accumulate as one FLOP, includes attention matrix products and excludes unsupported operations. The same calculation on the archived comparison architecture gives 21,931,656 parameters and 5,838,765,632 FLOPs. Classification heads with different class counts change the totals.

## Ablations

The repository supplies Pigeon and AV-FFIA variants with only the indicated model setting changed relative to each paper recipe. The all-token variant bypasses visual scoring and gathers no subset. The general-only variant removes the modality expert term and retains Top-1 general routing. The shared-FFN variant uses one shared expert. The alternative fusion operators replace the fusion stage. In these comparisons the implementation keeps the upstream selector fixed, a choice for an experimental detail left open in the manuscript. K=2/4/8 recipes support sensitivity experiments.

Architecture and frontend differences affect the checkpoint tensor layout. Earlier runs use the explicit archive architecture. [Historical architecture and counts](ARCHIVE_ARCHITECTURE.md)
