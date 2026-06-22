# Semi-Supervised Instance Segmentation for Turkey Detection

A semi-supervised pipeline for instance segmentation of turkeys in farm environments. The system starts with a small set of manually annotated images and iteratively expands its coverage by generating and merging pseudo-labels, reducing the need for expensive manual annotation.

## Overview

Manual annotation of every image in a large dataset is impractical. This pipeline uses a **self-training loop**: a YOLO segmentation model trained on sparse ground-truth annotations predicts masks on the rest of the dataset, and those predictions — filtered by IoU overlap — are added back as pseudo-labels for the next training round. Over successive iterations the model learns to cover more of the scene.

**Domain:** Top-down camera footage of turkey pens (Fraunhofer KINLI project).  
**Model:** YOLO11n-seg (nano segmentation head).  
**Class:** `turkey` (single class, id 0).

## Pipeline

```
Label Studio (annotations)  ──┐
                               ├──► split_data.py ──► semi_super_seg.py (iterations)
MinIO (images)             ──┘
```

### Step-by-step

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `get_LabelStudio_annot_data.py` | Downloads YOLO-format polygon annotations from Label Studio (project 5) |
| 2 | `get_LabelStudio_img_data.py` | Downloads matching images from MinIO — skips images with no annotation |
| 3 | `split_data.py` | Shuffles and splits dataset into train / val / test (80 / 10 / 10) |
| 4 | `semi_super_seg.py` | Runs one semi-supervised iteration: train → predict pseudo-labels → IoU filter → merge |
| 5 | `visualize_seg.py` | Overlays polygon masks on images for visual inspection |
| 6 | `check_iou.py` | Verifies IoU filtering between ground-truth and pseudo-labels |

### Semi-supervised iteration detail

Each call to `semi_super_seg.py` performs one iteration:

1. **Train** YOLO11n-seg on the current label set (ground truth or merged ground truth + pseudo-labels from the previous round).
2. **Predict** polygon masks on all train and val images with confidence ≥ 0.5.
3. **Filter** pseudo-labels: any predicted mask with IoU ≥ 0.7 against an existing ground-truth mask is dropped (prevents double-counting confirmed annotations).
4. **Merge** surviving pseudo-labels with the ground-truth labels to produce the label set for the next iteration.

Run the script repeatedly, incrementing `iteration` in the configuration block at the top of the file each time.

## Configuration

Key parameters in `params.yaml`:

```yaml
get_data:
  ls_url: <Label Studio URL>
  yolo:
    project_id: 5          # annotation project
train:
  num_epochs: 25
  model: yolo11n-seg.pt
  freeze: 15               # freeze first 15 backbone layers
split:
  train: 0.64
  val:   0.16
  test:  0.20
```

In `semi_super_seg.py`:

```python
conf_threshold  = 0.5   # minimum confidence to accept a pseudo-label
IOU_THRESHOLD   = 0.7   # suppress pseudo-labels that overlap GT at this IoU
epochs          = 2     # fine-tuning epochs per iteration
```

## Setup

**Requirements**

```
ultralytics
label-studio-sdk
minio
opencv-python
pillow
numpy
shapely
loguru
python-dotenv
tqdm
```

Install with:

```bash
pip install -r requirements.txt
```

**Credentials**

- Copy your Label Studio API token into a file named `token` in the project root.
- Create a `.env` file with MinIO credentials:

```
MINIO_ACCESS_KEY=...
MINIO_SECRET_KEY=...
MINIO_BUCKET=...
MINIO_PREFIX=...
```

## Usage

```bash
# 1. Download annotations
python get_LabelStudio_annot_data.py

# 2. Download matching images
python get_LabelStudio_img_data.py

# 3. Split into train / val / test
python split_data.py

# 4. Run semi-supervised iterations (edit `iteration` variable each time)
python semi_super_seg.py   # iteration 1 — trains on sparse GT, generates pseudo-labels
python semi_super_seg.py   # iteration 2 — trains on GT + pseudo, generates new pseudo-labels
# ... repeat as needed

# 5. Visualise merged labels
python visualize_seg.py
```

After each iteration, update the `data.yaml` paths (or the script configuration) to point to `./tmp/merged_labels/<train|val>` so the next round trains on the expanded label set.

## Dataset layout

```
Dataset/
  train/
    images/   *.jpg
    labels/   *.txt   (YOLO polygon format)
  valid/
    images/
    labels/
  test/
    images/
    labels/
  data.yaml
tmp/
  pseudo_labels/   (model predictions, per split)
  merged_labels/   (GT + filtered pseudo, used for next iteration)
```

## Results

### Pseudo-label expansion across iterations

The figures below show how the model's detections grow with each iteration. Turkeys shown with **yellow fill** are newly pseudo-labeled instances detected in that round; **green outlines** mark confirmed (ground-truth or accepted pseudo) masks.

**Picture 2** — two example images from early iterations:

![Pseudo-label growth across iterations 1–5](Results/display/Picture2.png)

- **Image 1, Iteration 1:** Only a handful of turkeys carry ground-truth annotations (green outlines). The model has very limited coverage.
- **Image 1, Iteration 2–3:** The model begins to detect additional turkeys (yellow fill) that were previously unannotated. These become pseudo-labels for the next round.
- **Image 2, Iterations 1→3→5:** A denser scene; the number of pseudo-labeled instances (yellow) increases steadily across iterations, progressively covering more of the flock.

### Convergence toward ground truth

**Picture 5** — a third example image compared against ground truth at later iterations:

![Convergence to ground truth at iterations 8 and 14](Results/display/Picture5.png)

- **Ground Truth:** Hand-annotated polygon masks (green outlines) covering all visible turkeys.
- **Iteration 8:** The model's segmentation already captures most individuals. Minor misses remain at the image periphery and in occluded regions.
- **Iteration 14:** The predicted masks closely match the ground truth. Coverage of the flock is near-complete, demonstrating that iterative pseudo-labeling allows the model to approach manual annotation quality without requiring manual effort for every image.

## Project structure

```
.
├── get_LabelStudio_annot_data.py   # download annotations from Label Studio
├── get_LabelStudio_img_data.py     # download images from MinIO
├── split_data.py                   # train/val/test split
├── semi_super_seg.py               # semi-supervised training loop
├── visualize_seg.py                # visualise polygon masks
├── check_iou.py                    # IoU filtering debug tool
├── params.yaml                     # pipeline configuration
├── Dataset/                        # labelled dataset
└── Results/                        # output visualisations
```

## Authors

Developed as part of the KINLI project at Fraunhofer ISE / Hochschule Offenburg.
