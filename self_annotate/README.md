# Self-Annotate

Extracts up to 25 stratified random frames per video (capped at 250 total) from `../../data/input` and moves them into seeded `train/` (70%), `val/` (15%), and `test/` (15%) splits inside `unannotated_frames/`.

## Directory Structure

```text
self_annotate/
├── README.md
├── extract_and_split.py
└── unannotated_frames/
    ├── train/
    ├── val/
    └── test/
```

## Annotation

Annotations still need to be created **manually or semi-manually** (such as auto-labeling with review/correction in **Roboflow**) before training.