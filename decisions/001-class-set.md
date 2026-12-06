# D-001: Which classes does the detector learn?

**Status:** DECIDED
**Decided by:** Muhammad Minhal Shafiq

## The question

BDD100K labels 10 object categories on every image: pedestrian, rider, car, truck,
bus, train, motorcycle, bicycle, traffic light and traffic sign. A detector can learn
all of them or a subset. Which ones does FieldVision's detector learn?

## Background

- The class set is a choice of which **existing** labels to train on. No new
  labelling is needed.
- The project's failure definition is "the detector missed a person". So
  **pedestrian and rider are compulsory**; everything else is context.
- More classes means a more realistic detector. Rare classes, though, add little
  but noise: a class with a few hundred examples is learned poorly and makes the
  per-class numbers jumpy.

## Options

| Option | Classes | For | Against |
| --- | --- | --- | --- |
| A. All 10 | everything BDD100K labels | Comparable with published BDD100K detection numbers | Train is nearly absent. Lights and signs are irrelevant to the failure question. |
| B. Person-only | pedestrian, rider | Smallest, fastest | A toy: no real driving detector looks like this |
| C. Recommended 5 | pedestrian, rider, car, truck, bus | Persons plus the most frequent road users | Leaves out cyclists' bicycles |
| D. 5 + bicycle | C plus bicycle | Cyclists are vulnerable road users, which matters at sidewalk height (the Oulu viewpoint) | One more fairly rare class |

## Recommendation

Option C, with D as an equally sound choice.

## Your decision

**Choice:** D: pedestrian, rider, car, truck, bus, bicycle

**Reason:** Took the recommended five and added bicycle.
_(Add your own one-line reason here if you like.)_

**Recorded in:** `configs/classes.yaml`, `DECISIONS.md`
