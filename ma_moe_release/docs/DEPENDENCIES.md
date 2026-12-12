# External audio encoder and initial weights

All manuscript recipes use torchvision MobileNetV2 and timm FastViT-T8. The historical AV-FFIA recipe under `configs/archive/` additionally uses the official U-FFIA `Cnn14_mobilev2` implementation. This external code and its weights are not copied into this release.

The dependency sources recorded by the original project are:

- U-FFIA repository: https://github.com/FishMaster93/U-FFIA
- Architecture: `models/model_zoo/revised_mobilenet.py` (class `Cnn14_mobilev2`).
- Pretrained weights linked by the U-FFIA README: https://drive.google.com/drive/folders/1fh-Lo3S7-aTgfPni5-IeG5_-P7MBKBfL

For the default layout, obtain the source in `external/U-FFIA/` and place the official audio initialization checkpoint at `pretrained/MV2/audio_best.pt`. Alternatively, configure `audio.source_path` and `audio.pretrained_path` to point to your copies. The loader checks the backbone tensor coverage; incompatible weights fail rather than silently leaving most of the encoder random.

A full MA-MoE fish checkpoint already contains the audio encoder weights. Evaluation needs the architecture source but does not need `audio_best.pt` or download ImageNet initialization weights. The external source file is imported as Python code: use the intended upstream copy.

The source hash used for the local validation is recorded in `validation.json`. No upstream git revision was available in the local source copy. Obtain data and dependencies under their own distribution terms; the author has not selected a repository-wide license for this package yet.
