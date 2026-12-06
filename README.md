# FieldVision

Label-free failure prediction for an object detector under distribution shift.

A monitor sees only a detector's inputs and outputs and flags frames where the
detector missed a person (pedestrian or rider). Monitors are calibrated on
BDD100K night and tested, unchanged, on BDD100K daytime rain and snow.

> Results will appear here once the sealed evaluation has run.

## Status

Work in progress. Nothing in this repository is a result yet.

## Licence

Code: GNU Affero General Public License v3.0 (see `LICENSE`), matching the
AGPL-3.0 licence of Ultralytics, which the training code depends on.

Data: BDD100K and anything derived from it (trained weights, corrected labels)
remain under the BDD100K terms and are not covered by the code licence.
