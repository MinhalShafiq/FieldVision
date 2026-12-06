# Settled decisions

These are fixed inputs to the project, not open questions. Most were settled in
FieldVision v1 and carry over unchanged. Changing one later needs a dated entry in
the amendments section at the bottom, with its reason.

Entries marked **TODO** still need the value from v1 filled in.

## Detector

| Decision | Value | Why |
| --- | --- | --- |
| Class set | pedestrian, rider, car, truck, bus, bicycle (6 of the 10 BDD100K detection classes) | Pedestrian and rider define a failure. Car, truck and bus are the most frequent road users and keep the detector realistic. Bicycle is kept because it is a vulnerable road user at sidewalk height. Motorcycle, train, traffic light and traffic sign are not used: rare or irrelevant to the failure question. |
| Input size | 640 px | Carried over from v1 |
| Architectures | YOLO11s, YOLO11m, one RT-DETR | Two CNN sizes plus a transformer detector, so the monitor is not tied to a single architecture |
| Training recipe | **TODO**: the frozen adapt\_concat recipe (epochs, optimiser, LR schedule, augmentations, pretrained init) | Carried over from v1 |
| Seeds | At least 5 per configuration, more if the re-measured paired SD needs it | See the seed table in the pre-registration |
| Deployed detector | **TODO**: the single model the monitors watch, for example YOLO11s seed 0 | Monitors are trained against one detector; the others feed baselines |

## Splits

Defined in `configs/splits.yaml` and built by `python -m fieldvision.data.splits build`.

| Split | timeofday | weather | Size | Sealed |
| --- | --- | --- | --- | --- |
| det_train | daytime | clear, overcast, partly cloudy | rest of group | no |
| det_dev | daytime | clear, overcast, partly cloudy | 2,000 | no |
| night_calib | night | clear, overcast, partly cloudy | rest of group | no |
| night_dev | night | clear, overcast, partly cloudy | 2,000 | no |
| night_sealed | night | clear, overcast, partly cloudy | 3,000 | **yes** |
| rain_probe | daytime | rainy | 300 | no |
| rain_sealed | daytime | rainy | rest of group | **yes** |
| snow_probe | daytime | snowy | 300 | no |
| snow_sealed | daytime | snowy | rest of group | **yes** |

Dawn/dusk, foggy, undefined, and rainy or snowy night frames are excluded everywhere.
All splits are drawn from the BDD100K train and val pools, because test labels are
not public. BDD100K stores one keyframe per video, so image-level splits do not leak
across videos.

**TODO**: the v1 split predicates were described as settled. Check that the table
above matches them, and record any difference here.

## Failure definition

A frame is a failure if the deployed detector misses at least one ground-truth
`pedestrian` or `rider` box with area above **TODO** pixels, at IoU 0.5, at the
deployed confidence threshold of **TODO** (chosen on det_dev).

## Sealing

* A sealed split is one on which no model has ever been run.
* Sealed splits are opened only through `fieldvision.sealed.load_split` with
  `--final-eval`, once each, from a clean commit. Every opening is logged in
  `splits/final_eval_log.jsonl`.
* Reviewing sealed labels without any model predictions, as the label audit does, is allowed.

## Measured from v1

| Quantity | Value |
| --- | --- |
| Paired seed SD, night dev mAP50-95 | **TODO** |
| Configuration it was measured on | **TODO** |

## Novelty scorer

DINOv2 ViT-S, k-nearest-neighbour distance to det_train features. **TODO**: the v1
details (k, layer, pooling, distance). In v2 it is a monitor baseline, not a selector.

## Amendments

None yet.
