# Historical training protocols and reference results

## Pigeon

The archived main run uses FastViT-T8 video features, ImageNet MobileNetV2 audio features, two fusion layers, temporal position embeddings, Top-4 audio selection, video-token AV pooling, modality-aware plus general experts, BCE, and router-balance weight 0.01. Modalities are sampled once per batch: AV/video/audio = 0.70/0.10/0.20. The recipe uses batch size 32, AdamW learning rate 1e-4, weight decay 0.05, a 100-epoch cosine schedule, and patience 10.

The historical split has 5,627 training and 1,407 test clips. It is not source-video-disjoint, and the test split participates in checkpoint selection (`val_split=test`). The published full-model reference is AV/A/V mAP = 85.12/32.67/83.17 at epoch 25. These scores are historical references, not independent held-out estimates from this release.

The packaged legacy monitor matches the restored multi-monitor logic used in the archived-protocol reproduction: AV improvement, audio improvement, simultaneous AV/video/audio improvement relative to the saved joint checkpoint, or meeting the historical accuracy thresholds resets patience. Improvement uses a strict 1e-4 threshold. For the full fish run, reaching the thresholds resets patience when the mean accuracy across the three conditions reaches a new high. The ablation runs follow AV-only early stopping. See [per-run training and checkpoint rules](TABLE3_RECIPES.md). Final reporting still selects the best AV checkpoint. Seed 42 and four workers follow archived defaults; the original Pigeon main log did not record those values.

`configs/archive/pigeon_validation.yaml` instead requires a separate validation split, selects by validation AV mAP and only resets patience on AV improvement. Its results belong to a different protocol. No automatic fallback from missing validation data to test data is allowed.

## AV-FFIA

The archived main-model record uses the U-FFIA pretrained audio encoder, 64 kHz waveform input, 10 video frames, FastViT-T8, Top-4, all-token AV pooling, and AV/video/audio sampling = 0.50/0.25/0.25. It uses BCE despite having single-label targets, and selects using validation AV accuracy. The audio frontend values are preserved from the recorded profile, including `fmax=128000`; changing that historical setting changes the frontend.

The paper's full-model row comes from epoch 21 (AV/A/V accuracy = 94.29/85.21/92.93), while a later best-validation epoch exists in the training record. Other fish ablation rows also use specified early epochs rather than one uniform final best-validation procedure. This release does not force selection of epoch 21; use `training.save_every=1` if retaining all epochs is necessary for an explicitly predeclared comparison.

## Historical Table 3

The [release table](../results/table3_reference.csv) uses AV/audio/video column order. The [per-row provenance](../results/table3_provenance.json) preserves same-epoch scores, source hashes and the four AV-FFIA values confirmed for release. The original PDF's Table 1 reverses the full model's AV-FFIA audio-only and video-only values relative to the archived metric keys. See the [Table 3 records](TABLE3_RECIPES.md) for the source of each ablation score.

## Scope of the refactor

Model state-dict names are preserved. Hyperparameters and paths are explicit. Training/selection/evaluation are separated into maintainable modules. The new loader skips a duplicate, unused fish logmel calculation; the waveform consumed by the model remains unchanged. `top_k: null` explicitly implements the all-token ablation. Pretrained initialization can be disabled for offline tests or when loading a full model checkpoint.

The release does not claim exact training-trajectory identity: loader RNG consumption, library versions, CUDA kernels and the rewritten evaluation schedule can affect it. The legacy recipes describe historical settings; they are not a promise to recover the exact reference percentages. Kinetics-Sounds and third-party comparison methods are not included as verified recipes in this initial package; Pigeon and AV-FFIA are the verified scope.
