# Table 3 training and checkpoint records

The [archived configuration files](../configs/archive/) preserve the recorded runs in the table below. The default [manuscript recipes](../configs/) implement the method described in the PDF and require newly trained weights. The original scores and checkpoints in this document belong to the archived runs. “Budget” is the configured number of epochs for cosine annealing. “Reported” is the epoch used for the paper. “Best AV” is the epoch selected by the run's AV validation metric. On Pigeon the historical validation split was the test split.

| Configuration | Pigeon budget / reported / best AV | AV-FFIA budget / reported / best AV |
| --- | --- | --- |
| Concat | 100 / 19 / 19 | 50 / 7 / 47 |
| Self-attention | 100 / 26 / 26 | 50 / 10 / 47 |
| Cross-attention | 50 / 22 / 22 | 50 / 12 / 29 |
| w/o modality experts | 50 / 25 / 25 | 50 / 22 / 34 |
| w/o both expert groups | 50 / 16 / 22 | 30 / 10 / 28 |
| w/o audio token selection | 50 / 17 / 17 | — |
| Full MA-MoE | 100 / 25 / 25 | 100 / 21 / 75 |

The two full models used batch size 32. Each of the 11 verified ablation runs used microbatches of eight clips, four gradient accumulation steps, and an evaluation batch size of eight. Modality sampling occurs once per microbatch. The archived ablation trainer divided every microbatch loss by four, including in the shorter final update of each epoch. The corresponding YAML recipes preserve this behavior. The queue script specifies two loader workers. The final runs used the budgets above, including a 30-epoch run for the shared-FFN fish model. The archived fish general-only record ends at epoch 34 of its 50-epoch budget before early stopping fired.

All verified fish ablations requested video-token AV pooling. This changes the expert ablation paths, while the alternative fusion implementations use their own pooling. The full fish model uses all-token AV pooling. Its result and the expert ablation results therefore vary in both pooling and expert design. The full Pigeon model and its verified ablations use the video-token AV pooling setting.

The ablation trainer stops after ten epochs without an AV improvement. Its joint checkpoint tracks the minimum of the AV, video and audio metrics, and it saves a threshold checkpoint whenever all three modality accuracies reach their archived thresholds. The fish trainer evaluated the test split each epoch. `history.jsonl` stores those results under `test`. Checkpoint decisions in the trainer use `validation`. For fish, several manuscript rows were taken from earlier epochs as listed above. The reported epoch's three scores can be read from the same entry in `history.jsonl`.

The full runs used a different stopping rule. Along with AV and audio improvements, the joint checkpoint requires all three modality scores to improve. For the full fish model, once all three accuracy thresholds are met, a new high in the mean accuracy over the three modes updates its threshold checkpoint. Replaying the archived per-epoch metrics reproduces all four checkpoint save lists and the observed stopping behavior for all 13 runs, including epochs 45 and 88 for the full models. This verifies the selection code on recorded metrics. It does not establish bitwise training reproduction or the value of an unrecorded threshold below the resolution of the logs.

The [release table](../results/table3_reference.csv) includes four AV-FFIA values confirmed for publication. The video-only score without modality experts is 91.43% (the archived epoch gives 93.43%). Without audio token selection the AV, audio-only and video-only scores are 92.93%, 82.79% and 90.14%. The original PDF reports the AV score. The archive contains no independent run for this row, and its fish encoder already retains all four audio tokens at K=4.

## Sources

The [per-row records](../results/table3_provenance.json) give archived scores as fractions in `test_metrics`. Where present, `release_confirmed_percent` gives the final values for the corresponding cells in the release table. The original log hashes and epoch numbers refer to the archived scores.

| Original log filename | SHA-256 |
| --- | --- |
| `ablation_pigeon_queue.log` | `aea1064f1d1e34cda1ef9dfc4284854cd84e3bd4ddbd8910cd005a9987ffe30b` |
| `ablation_fish_queue.log` | `a6bb4099f121857b07b3feea2ccb37bf1a14dff9d0d41a40f0657fb232f52d90` |
| `ablation_fish_no_moe.log` | `61f2c0d16e7797d0577350f02ea08593bd414dc59ff1eeed3ebec87ef84518ad` |
| `uffia_v2_avffia_fastvit_t8_mode_top1g3_pos_balance_bs32_evaltest.log` | `70c3782bdbd70f6ecf1afa516e501748415e1f8ec13e808d9bc514e6a4ba2773` |
