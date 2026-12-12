# Data inputs

For portable datasets, place one WAV per clip under `data.root/audio/<clip_id>.wav` or `data.root/audio/<source_video>/<clip_id>.wav`. A CSV `audio_path` takes precedence and resolves relative to `data.root` unless it is absolute. When moving a dataset with absolute CSV paths, update those paths before evaluation.

## Manuscript frontend

Section 3.2 specifies 16 kHz audio, a 512-point FFT, 128 Mel bins and ten 224 × 224 video frames per clip. The paper recipes use the same `paper_logmel` frontend across Pigeon, AV-FFIA and Kinetics-Sound. It mixes channels to mono, resamples to 16 kHz and produces a one-channel spectrogram for MobileNetV2. AV-FFIA uses the clip WAV directly with this frontend.

The paper leaves the window, hop and normalization unspecified. The release uses a 512-sample Hann window, a 160-sample hop (10 ms), centered frames with zero boundary padding, power spectra and area-normalized Slaney filters from 0 to 8 kHz. Each clip is converted to natural-log Mel power using a floor of 1e-10, truncated or zero-padded to 1,024 frames and standardized. The model bilinearly resizes the time–Mel grid to 224 × 224. The configured Slaney bank has support in every one of its 128 output bins. These choices define the paper implementation supplied here.

## Dataset layout

**Pigeon.** The archived dataset has a different layout. Its split CSVs contain `clip_id` and `source_video`. The original WAVs are in `../audio_4s/<source_video>/<clip_id>.wav`, relative to the prepared dataset. The loader recognizes this layout after checking `data.root/audio`. For a separate WAV directory set `audio.wav_root=/path/to/audio_4s` (relative paths resolve from the working directory). This setting applies to rows without an explicit `audio_path` and requires a matching WAV.

The archived `wave/<clip_id>.npy` files contain ten overlapping one-second windows at 32 kHz. Concatenating them creates ten seconds of audio from a roughly four-second clip. Conference reproduction uses the original WAV. Single-waveform 32 kHz arrays are supported. A new run that deliberately uses stacks of windows must set `audio.allow_windowed_npy=true`. Checkpoints with older embedded configs retain their windowed-array fallback and emit a warning when it is used.

**AV-FFIA.** The official-split CSVs specify a WAV in `audio_path`. The training, validation and test splits contain 21,453, 2,800 and 2,800 clips respectively. Each validation and test split has 700 clips for each of the four classes. The archived U-FFIA audio profile reads the WAV, resamples to 64 kHz where necessary, and truncates or pads to 128,000 samples (2 s). The U-FFIA frontend processes that waveform in the model.

**Video.** The conference recipes load ten ordered JPEG frames per clip, resize each to 224 × 224, and apply ImageNet normalization. Pigeon archive preparation sampled frames across the clip and letterboxed them to 192 × 192 before saving JPEGs. To reproduce the historical input, use the prepared frames or apply the same extraction and letterboxing.

**Kinetics-Sound.** Prepared clips use the same CSV and JPEG directory layout. The locally available split has 32 categories and sound files in `data.root/audio/`. Preserve the class order from `categories.txt`. Absolute WAV paths in the split CSVs must refer to the machine running the evaluator, or be converted to paths relative to the prepared dataset.
