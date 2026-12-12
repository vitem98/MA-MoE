# Validation scope

The manuscript implementation was exercised in Python 3.10.22 with torch 2.4.1, torchvision 0.19.1, torchaudio 2.4.1 and timm 1.0.9. The offline suite checks the layer equations numerically, routing probabilities and counts, gradient flow through retained features, global pooling, missing-sensor inference, controlled ablations, the audio frontend, config inheritance and checkpoint reloads.

```bash
python -m unittest discover -s tests -v
```

For each of Pigeon, AV-FFIA and Kinetics-Sound, a small end-to-end check ran the public training and evaluation commands on real media. Each run used two training clips and two test clips, plus two validation clips for AV-FFIA and Kinetics-Sound. The check retained the paper architecture, actual class lists, 10-frame inputs and manuscript frontend. For this functional check only, it used one epoch, batch size two, CPU and random initialization. The reloaded checkpoint produced the same primary metrics and arithmetic mean as the trainer. Pigeon completed with just train and test manifests. These checks establish input and pipeline behavior. Full-dataset training of the paper recipes remains unmeasured.

The archive architecture retains the historical parameter layout. It loaded the archived Pigeon weights strictly and produced identical logits to the frozen model in each input condition on matched inputs. Historical full-test GPU evaluations are recorded in [checkpoint_reevaluation.json](checkpoint_reevaluation.json). The [Table 3 records](TABLE3_RECIPES.md) identify the sources of the released ablation scores. A separate [packaging record](packaging_validation.json) contains the offline checks performed on the source ZIP.
