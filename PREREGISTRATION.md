# FieldVision pre-registration

This document fixes, **before any sealed data is evaluated**, what FieldVision
measures, how it measures it and what would count as each claim being true or
false. It is committed and tagged `prereg-v1`. It is never edited afterwards;
any change goes in the dated **Amendments** section at the end, with its reason.

**State at registration:**
- No model has been run on any sealed split, and `splits/final_eval_log.jsonl`
  is empty.
- No failure monitor or baseline has been computed on any split.
- The only model outputs seen are those of YOLO11s seed 0 on four non-sealed
  splits (det_dev, night_dev, rain_probe, snow_probe), used to fix the threshold
  and size numbers below (`scripts/failure_survey.py`).

## 1. Question

Can a **label-free monitor**, calibrated on night driving, predict frames where
a daytime-trained object detector **misses a person**? And does it keep working
under shifts it never saw, daytime **rain** and **snow**?

## 2. Data and sealing

**Images and labels:**
- BDD100K 100k images with the 2018 detection labels: Zenodo record 7332349,
  `bdd100k.zip`, MD5 `10807adc4280714cbc38d4399f4a9352`.
- The det_20 label release has no working official source and is not used.
- Splits are built by `python -m fieldvision.data.splits build` from
  `configs/splits.yaml` (SHA-256 `01477ea9bbe1465e81d02acb989c3f7361dd4e6c5cf4f801f9df167d640bfe63`,
  seed 20230660).

| Split | Frames | Sealed | Manifest SHA-256 |
| --- | ---: | --- | --- |
| det_train | 25,708 | no | `813603b7caa7cf33256d074c1dfc474640889383a78c8fc8fa41646e2a9357a4` |
| det_dev | 2,000 | no | `be261d3c0e829df5466357eed2b44e76f3611b27871597704fc4977c381d6542` |
| night_calib | 21,302 | no | `acdcc00d6674df55fbda869d44d28c2ca1ba553b43c459488baebeeefd4df28c` |
| night_dev | 2,000 | no | `04152dcf7a23fdd2e1018484c09d6f7d61cc80098efdc20a1e4fbcb02b682350` |
| night_sealed | 3,000 | **yes** | `56435424ccdac143576c68ce3dd67f1246cf8f2e28bbb2ebb3f2a1a6e83a5f05` |
| rain_probe | 300 | no | `e88defe063ae182d14082e7d8f0e3aa2e5e7528f9f924c7dffc1ff257724e3d9` |
| rain_sealed | 2,618 | **yes** | `3a75d558e2224afdae1d24c52c26951a62edcc3f405759566370c41524c8354f` |
| snow_probe | 300 | no | `57e5c57fbf76842b49c8eef40996d43b184bd94ede067d21af19d736a2486b70` |
| snow_sealed | 2,984 | **yes** | `4e2d1172160109dcfd32ca0b05868fcf9a98dfbfdd36cffd502715be32232d34` |

**Groups:**

| Split family | Time of day | Weather |
| --- | --- | --- |
| det_* | daytime | clear, overcast or partly cloudy |
| night_* | night | clear, overcast or partly cloudy |
| rain_* | daytime | rainy |
| snow_* | daytime | snowy |

Everything else is excluded.

**Sealing:** a sealed split is opened only by the final evaluation, through
`fieldvision.sealed.load_split(..., final_eval=True)`, **once**, from a clean git
tree. Each opening is logged. Reading sealed *labels* without any model, as the
label audit does, is allowed.

### Sealed-set sizes and expected precision

Each sealed set's expected number of **failure frames** (section 4) was
estimated from the deployed detector's failure rate on the matching non-sealed
split. The plan's target is at least 300 failure frames per set (recall
interval about ±5.7 points).

| Sealed set | Size | Rate on non-sealed twin | Expected failure frames (95% range) | Recall ± at that count |
| --- | ---: | ---: | ---: | ---: |
| night_sealed | 3,000 | 11.6% (night_dev) | 348 (308–392) | ±5.3 |
| rain_sealed | 2,618 | 21.7% (rain_probe) | 567 (455–698) | ±4.1 |
| snow_sealed | 2,984 | 20.3% (snow_probe) | 607 (482–753) | ±4.0 |

The sizes are final. If a set turns out to hold fewer failure frames, its wider
interval is reported; no claim is shrunk afterwards.

## 3. Detectors

**Training:**
- 13 detectors were trained on det_train: YOLO11s seeds 0–4, YOLO11m seeds 0–4
  and RT-DETR-l seeds 0–2. All are COCO-pretrained and fully fine-tuned for 100
  epochs at imgsz 640, with Ultralytics 8.4.130 defaults (optimizer=auto, which
  selects MuSGD lr 0.01, momentum 0.9), batch 64 on one GH200.
- **Seed spread** (SD of det_dev mAP50-95): YOLO11s 0.0024, YOLO11m 0.0020.
- **RT-DETR-l seeds 3–4 were not trained.** The Roihu budget ran out, and the
  remaining hardware (A30, 24 GB) cannot run the same recipe.

**Deployed detector:** YOLO11s seed 0, `last.pt` (epoch 100). SHA-256:
`6fb435191665e1ad156147f55d8366b2c1f6aee498e8532622b38e406ecefda8`.

**Ensemble for the disagreement baseline:** YOLO11s seeds 0–4, `last.pt`.

| Seed | SHA-256 |
| ---: | --- |
| 1 | `e8fc35c036d4a4209db4ca73617ce55895a3a218b3b920e48e5ae559ad06059e` |
| 2 | `ab7f95ca760f428fef0be959501b6044be4086d90e04f6ac3f5a5f26004f993c` |
| 3 | `f21d8ec9e1a5dc08dd699df8e8535467b15724064206fccc4faca3b18b7bf9e4` |
| 4 | `afe86f24a0eaf111cff9c4e3baf63fcb02f6d6aa615f0e45febea919ac00ba3f` |

**Inference:** all model inference for this study runs on NVIDIA A30 GPUs (FP16,
imgsz 640, max 300 detections, NMS IoU 0.7), keeping detections down to
confidence 0.001 (`fieldvision.detect`).

## 4. Failure definition (the dependent variable)

A frame is a **failure** if the deployed detector misses at least one
ground-truth person box with:
- **area ≥ 576 pixels (24×24)** in the original 1280×720 image (boxes clipped to
  the image)
- at **IoU 0.5**
- among detections with **confidence ≥ 0.21**

**Definitions:**
- **Person** means the `pedestrian` or `rider` class. The 2018 name `person` is
  mapped to `pedestrian`.
- **Matching** is greedy and one-to-one, by descending confidence.
  **Person-agnostic:** a rider detection may find a pedestrian, and vice versa.
  All person ground truth takes part in matching; the area limit decides only
  which *misses* count.
- **The 0.21 threshold** maximises person box F1 on det_dev (0.01 grid).

Implemented in `src/fieldvision/failures.py`.

## 5. Monitors and baselines

Every method outputs one **score per frame**, where a higher score means "more
likely a failure". The list is closed: nothing is added after results are seen.

**Trivial baselines:**
1. **Max detection confidence:** the score is −(the highest confidence of any
   box in the frame).
2. **Mean person confidence:** the score is −(the mean confidence of person boxes
   with confidence ≥ 0.21). A frame without any such box scores 0.
3. **Number of person detections:** the score is −(the count of person boxes with
   confidence ≥ 0.21).
4. **Image brightness:** the score is −(the mean pixel intensity in grayscale).

**Strong baselines:**

5. **Ensemble disagreement:** 1 − the mean over the 10 seed pairs (YOLO11s seeds
   0–4, `last.pt`) of the person-box F1 between the two seeds' person boxes, at
   confidence ≥ 0.21 and IoU 0.5. A frame where no seed has a person box scores
   0.
6. **DINOv2 novelty:**
   - **Model and input:** DINOv2 ViT-S/14 (official weights), input resized to
     448×252.
   - **Feature:** the final-layer CLS token, L2-normalised.
   - **Score:** the Euclidean distance to the 50th nearest det_train frame
     (all 25,708).

**Learned monitors**, trained on night_calib failure labels only:

7. **Gradient-boosted trees:** scikit-learn `HistGradientBoostingClassifier` with
   default hyperparameters and `class_weight="balanced"`, early stopping on the
   held-out part of night_calib (below). Its 39 input features are:
   - a 20-bin person-confidence histogram over 0.001–1
   - counts of boxes at confidence ≥ 0.21, for persons and for each of the 6
     classes (7)
   - the min, median and max area of person boxes at ≥ 0.21, and the share of
     those under 576 px (4)
   - max confidence of any box; max person confidence; mean person confidence
     at ≥ 0.21; number of boxes at ≥ 0.001; number of person boxes with
     confidence in [0.05, 0.21); number of overlapping person-box pairs at
     IoU ≥ 0.5 (6)
   - mean and standard deviation of grayscale intensity (2)
8. **MLP on deep features:**
   - **Input:** the deployed detector's three neck feature maps (the inputs of the
     detection head), each average-pooled over space and concatenated, then
     joined with the DINOv2 CLS embedding.
   - **Architecture:** 2 hidden layers of 256 units, ReLU, dropout 0.2.
   - **Training:** AdamW (lr 1e-3, weight decay 1e-4), class-weighted binary
     cross-entropy, batch 256, at most 100 epochs, early stopping on the held-out
     part.
   - **Seeds:** trained with seeds 0–4 on GPU. The reported score is that of the
     five-seed mean prediction.

**Training rules:**
- **night_calib** is split once into **90% training** and a **10% held-out
  part**, seed 20230660.
- **The held-out part** is used for early stopping and for freezing alarm
  thresholds (section 6).
- **night_dev** is used only to report development results and to dry-run
  threshold transfer. It never selects a setting, with one exception: the
  pre-specified selection rule in claim 2.

All model computation (detection, neck features, DINOv2, MLP training) runs on
GPUs.

## 6. Metrics

**Primary endpoint:** **recall at 5% FPR**, computed **within** each sealed set
(**ranking transfer**):
1. The alarm level is the score that 5% of that set's non-failure frames exceed.
2. Recall is the share of failure frames scoring above it.

**Evaluation population:**
- **Primary:** all frames of the set.
- **Secondary:** only frames containing at least one person box of area ≥ 576 px.

**Secondary metrics:**
- **AUROC.**
- **Area under the risk–coverage curve.**
- **Threshold transfer:** the alarm level giving 5% FPR on the held-out part of
  night_calib is frozen and applied unchanged to each sealed set, reporting the
  realised FPR and recall.

## 7. Claims

Each claim is a falsifiable sentence with the test that settles it. All tests
use α = 0.05.

1. **A learned monitor beats max detection confidence at night.**
   - **Test:** for each learned monitor, the paired image-level bootstrap of
     (its recall at 5% FPR − baseline 1's) on night_sealed. One-sided p-values,
     with Holm correction over the 2 learned monitors.
   - **Holds if** at least one learned monitor's adjusted p < 0.05.
2. **A monitor calibrated on night keeps at least 80% of its night recall at 5%
   FPR on rain and on snow.**
   - **Which monitor:** the learned monitor with the higher night_dev recall at
     5% FPR. This choice is made on night_dev before any sealed evaluation.
   - **Test:** for each shift, the bootstrap distribution of (shift recall ÷
     night recall), with night_sealed and the shift set resampled independently.
     H0: ratio < 0.80, one-sided, with Holm correction over rain and snow.
   - **Holds for a shift if** its adjusted p < 0.05, which is equivalent to the
     lower bound of the matching one-sided interval being at least 0.80.
3. **Label errors measurably change the detector's night accuracy.**
   - **Test:** on the 1,000 audited night_sealed images, compute the deployed
     detector's **person AP50-95** with the original labels and with the
     corrected labels.
   - **Holds if** |corrected − original| exceeds the half-width of the 95%
     image-level bootstrap interval of the original estimate.
4. **Label correction changes the ranking of architectures.**
   - **Test:** on the 1,000 audited images, take seed-averaged person AP50-95 for
     YOLO11s (5 seeds), YOLO11m (5) and RT-DETR-l (3), with original and with
     corrected labels. For each of the 3 pairs, the bootstrap probability that
     the ordering under corrected labels differs from the ordering under
     original labels.
   - **Holds if** any pair's flip probability exceeds 0.95.

**Wording note:** claims 3 and 4 use **person** AP, not all-class mAP, because
the audit covers person labels only (section 9).

## 8. Statistical protocol

- **Bootstrap:** 10,000 resamples over **images**, never over detections, for
  every monitor metric and AP. Comparisons between methods use **paired**
  resampling, with the same image draws for both.
- **AUROC differences:** DeLong's test as a cross-check.
- **Intervals:** every reported number has a 95% interval; every individual
  seed is reported.
- **Multiple comparisons:** Holm correction within each claim, as specified in
  section 7.
- **Audit rates:** Clopper–Pearson intervals on stratum-weighted proportions,
  with sample sizes and weights reported.
- **Stopping rule:** if the learned monitors tie the trivial baselines, the tie
  is reported with its interval and the project is complete. Nothing is added to
  break the tie.

## 9. Label audit protocol

The audit runs **before** the sealed evaluation, on night_sealed labels,
**prediction-blind**: no model output for these images is computed or shown.
The audit tool (`fieldvision` audit page) cannot load predictions.

**Sample:** 1,000 images, stratified random over scene × object density, drawn
by `python -m fieldvision.audit_sample` with seed 20230660.
- **Scene:** city street / highway / residential and other.
- **Object density:** boxes of the 6 classes ≤7 / 8–13 / ≥14.
- **Allocation:** proportional.
- **Manifests:** `audit/night_audit_sample.txt` and
  `audit/night_agreement_subset.txt` (100 images). Their hashes and the stratum
  weights are in `audit/sample_meta.json`.

| Stratum | Population | Sampled |
| --- | ---: | ---: |
| city street, ≤7 boxes | 572 | 191 |
| city street, 8–13 | 735 | 245 |
| city street, ≥14 | 653 | 218 |
| highway, ≤7 | 461 | 153 |
| highway, 8–13 | 236 | 79 |
| highway, ≥14 | 114 | 38 |
| residential+other, ≤7 | 59 | 20 |
| residential+other, 8–13 | 73 | 24 |
| residential+other, ≥14 | 97 | 32 |

**Scope:** person labels only (`pedestrian`, `rider`), checked over the whole
image.

**Label rules:**
- A person is labelled if they are at least 24×24 px **or** clearly identifiable.
- A rider is a person on a bicycle or motorcycle.
- Occluded people are boxed at their visible extent.

**Error types:**
- **Missing box.**
- **Spurious box.**
- **Wrong class:** pedestrian ↔ rider, or a person labelled as another class.
- **Misplaced box:** the correct box would have IoU < 0.7 with the existing one.

**Agreement:** the 100-image subset is re-audited at least 7 days after the first
pass, without access to it. Reported as Cohen's κ for "image has any error" and
box-level agreement (F1 at IoU 0.5).

**Reporting:**
- Image-level and box-level error rates per error type, with Clopper–Pearson
  intervals and stratum weights.
- Monitors are evaluated on the full night_sealed set with original labels, and
  on the 1,000-image subset with corrected labels; both are reported.

## 10. Known deviations from the original plan

Stated here so that none of them can be mistaken for a post-hoc change:
- **Stage 1 dropped:** the v1 re-run appendix was dropped because the v1 code is
  lost.
- **RT-DETR-l has 3 seeds,** not 5.
- **DDP scaling** was measured on 1, 2 and 4 GPUs of one node. 8 GPUs across 2
  nodes was not measured, because the Ultralytics trainer only supports
  single-node DDP.
- **Training and inference ran on different GPUs:** training on Roihu (GH200),
  inference and everything after it on Lehmus (A30). A re-validation of
  YOLO11s seed 0 on det_dev on an A30 (`slurm/lehmus_val.sbatch`) is reported
  with the results; it is a sanity check, not a claim.
- **The audit covers person labels only,** so claims 3 and 4 use person AP
  (section 7).

## Amendments

### Amendment 1 (2026-12-23): GPU tree monitor and a pre-specified settings search

**State when written:**
- No monitor or baseline has been trained or scored on any split.
- No sealed split has been opened.
- The only model outputs computed are detections, neck features and DINOv2
  embeddings on non-sealed splits.

**Reasons:**
1. **The GPU rule.** Every model computation in this project runs on a GPU. The
   registered Monitor 1 (scikit-learn `HistGradientBoostingClassifier`) has no
   GPU implementation.
2. **Best settings, chosen fairly.** Both learned monitors should use the best
   settings that can be found without touching evaluation data, rather than
   library defaults.

**Changes to section 5:**

- **Monitor 1 (method 7)** becomes **XGBoost 3.5.0** trained on the GPU:
  - `device="cuda"`, `tree_method="hist"`, `objective="binary:logistic"`,
    `eval_metric="logloss"`
  - `scale_pos_weight` = non-failures ÷ failures in its training data
  - up to 2,000 trees, with early stopping after 50 rounds without improvement
  - `random_state` 20230660
  - **Inputs:** the same 39 features.
  - **Settings searched:** all 128 combinations of `max_depth` {3, 5, 7, 9} ×
    `learning_rate` {0.03, 0.1} × `min_child_weight` {1, 10} × `subsample`
    {0.7, 1.0} × `colsample_bytree` {0.7, 1.0} × `reg_lambda` {1, 10}.
- **Monitor 2 (method 8)** keeps its inputs, AdamW, class-weighted binary
  cross-entropy, batch 256 and at most 100 epochs. Also fixed:
  - **Inputs are standardised:** z-scores using the training data's mean and
    standard deviation.
  - **Early stopping:** patience of 10 epochs on validation loss, restoring the
    best epoch.
  - **Settings searched:** all 48 combinations of hidden layers {1, 2, 3} × width
    {256, 512} × dropout {0.1, 0.3} × learning rate {3e-4, 1e-3} × weight decay
    {1e-4, 1e-2}. The registered 2 × 256 setting is one of them.
  - **Seeds:** the search uses seed 0. The final monitor is trained with seeds
    0–4 and scores frames with the mean prediction, as registered.

**How the best settings are chosen, for each monitor separately:**

1. **Data:** only the **90% training part of night_calib**. The 10% held-out
   part, night_dev and every sealed split take no part in the search.
2. **Folds:** that part is divided into 5 stratified folds (scikit-learn
   `StratifiedKFold`, shuffled, seed 20230660).
3. **Training within a fold:** each combination is trained on 4 folds and scored
   on the fifth. Early stopping uses a stratified 10% slice of the 4 training
   folds (seed 20230660), never the scored fold.
4. **Ranking:** combinations are ranked by **mean recall at 5% FPR** over the 5
   scored folds, the primary endpoint.
   - **Ties:** combinations within 0.001 of the best are separated by mean AUROC,
     then by the simpler model (shallower trees, or fewer parameters).
5. **Final fit:** the winner is retrained on the whole 90% part, with early
   stopping on the 10% held-out part, as registered.
6. **Reporting:** every combination's cross-validation results are reported.

**Unchanged:**
- The evaluation population, metrics, claims, statistics and audit protocol.
- Freezing alarm thresholds on the held-out part.
- The rule that night_dev never selects a setting.
- **The baselines (methods 1–6) are not tuned.** The comparison is therefore
  "tuned learned monitors against fixed baselines", and the README says so.

**Hardware:** all of this runs on NVIDIA A30 GPUs.

