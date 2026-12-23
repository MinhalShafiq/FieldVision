# Label audit: how to run it

The audit protocol is fixed in `PREREGISTRATION.md`, section 9. This page is
only the practical how-to.

## Pass 1: 1,000 images

On Lehmus, in the desktop session, open a terminal:

```
cd ~/FieldVision
source env/lehmus.sh
python -m fieldvision.audit_tool --pass 1
```

Then open Firefox at <http://127.0.0.1:8765>.

- **Progress is saved image by image** in `audit/pass1/`. Stop any time with
  Ctrl+C and restart later; the page resumes at the first unaudited image.
- **The page shows only the original BDD100K labels.** It cannot show model
  output.

## What to do on each image

1. **Check every person box** (green): click it, then press
   - **1** if it is correct (the default)
   - **2** if there is no person there (spurious)
   - **3** if it has the wrong class: pedestrian ↔ rider, or not a person class
   - **4** if it is badly placed (the right box would overlap it by less than
     about 70%); then drag the corrected box
2. **Look for unlabelled people:** press **H** to hide all boxes and scan the
   image, zooming with **+** if needed. Drag a box around each person that has
   no label. Choose the class first with **P** or **R**.
3. **Non-person boxes** (grey, dashed; toggle with **O**): if one is actually a
   person, select it and press **3**.
4. Press **Enter** to save and go to the next image.

**Label rules:**
- A person is labelled if at least 24×24 px **or** clearly identifiable.
- A rider is a person on a bicycle or motorcycle.
- Occluded people are boxed at their visible extent.

## Pass 2: 100-image agreement check

At least 7 days after the last pass-1 save:

```
python -m fieldvision.audit_tool --pass 2
```

It shows only the 100 agreement images, with the original labels, and nothing
from pass 1. It refuses to start earlier, or before pass 1 is complete.
