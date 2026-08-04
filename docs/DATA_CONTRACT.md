# Dataset Contract

## Tracking input

`pigmot track` accepts four input forms:

1. A video file supported by OpenCV.
2. A directory containing image files.
3. One MOTChallenge sequence containing `img1/`.
4. A directory whose immediate children are MOTChallenge sequences containing
   `img1/`.

Frames are processed in sorted filename order. Frame numbers start at one, as
required by MOTChallenge.

## Evaluation input

`pigmot evaluate` expects a split root at:

```text
<dataset_root>/<split>/<sequence>/
  img1/
  gt/gt.txt
  seqinfo.ini
```

`gt.txt` must be MOTChallenge-compatible. The project does not assume a pig
class id, modality name, camera id, or train/validation split convention.
Record those choices in a versioned dataset manifest next to the data, not in
the tracker code.

## Adding a dataset

Keep raw data outside Git. Add only a small adapter in
`src/pigmot/dataset.py` when a source cannot be represented by the four input
forms above. The adapter must yield `(frame_index, bgr_image)` and must not
alter tracker behavior. Add a fixture and test for the adapter before using it
for a benchmark.

## Cross-modal convention

Run each physical stream as an independent MOT sequence first. Use stable
sequence names that encode camera and modality, for example
`C1_RGB_day_001` and `C1_NIR_night_001`. Cross-modal identity reconciliation
is a separate experimental layer and should write a derived artifact rather
than overwriting per-stream MOT predictions.
