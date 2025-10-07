import os
from ultralytics import YOLO
from glob import glob
from PIL import Image
import numpy as np
import cv2
import torch
import gc

# ===========================
# CONFIGURATION
# ===========================
dataset_yaml_path = './Dataset/data.yaml'  # Update this to your real YAML file
trained_model_name =  'yolo11m-seg.pt'     #'best.pt'  # Update this to your trained model name
conf_threshold = 0.3
epochs = 70
iteration = 14                          # Update this for each iteration
IOU_THRESHOLD = 0.7

# Paths for both train and val sets
splits = {
    "train": {
        "images": "./Dataset/train/images",
        "labels": "./Dataset/train/labels",
        "pseudo_labels": "./Label_Pseudo/pseudo_labels_{}/train".format(iteration),
        "merged_labels": "./Label_Pseudo/merged_labels_{}/train".format(iteration)
    },
    "val": {
        "images": "./Dataset/valid/images",
        "labels": "./Dataset/valid/labels",
        "pseudo_labels": "./Label_Pseudo/pseudo_labels_{}/val".format(iteration),
        "merged_labels": "./Label_Pseudo/merged_labels_{}/val".format(iteration)
    }
}

# ===========================
# TRAINING STEP
# ===========================
print(f"🚀 Training YOLOv8-seg on sparse annotations (iteration {iteration})...")
model = YOLO(trained_model_name)
model.train(
    data=dataset_yaml_path,
    epochs=epochs,
    batch=32,
    imgsz=640,
    project='training_runs',
    name=f'pseudo_iter_{iteration}',
    # augmentation configs
    flipud=0.5,               # vertical flip (50% chance)
    fliplr=0.5,               # horizontal flip (50% chance)
    mosaic=0.2,               # enable Mosaic augmentation
    cutmix=0.5,               # enable CutMix augmentation
    #mixup=0.2,                 # enable MixUp with probability 0.2
    copy_paste_mode='mixup',  # copy-paste mode
    copy_paste=0.5,
    #translate=0.2,
    degrees=10.0,              # random rotation ±10 degrees
    #scale=0.5,                 # random scale gain
    shear=2.0,                 # shear angle
    perspective=0.001,        # random perspective warp
    #hsv_h=0.015,               # HSV hue augmentation
    hsv_s=0.7,                 # HSV saturation
    hsv_v=0.4,
    erasing=0.3               # random erase 
)

gc.collect()
torch.cuda.empty_cache()

trained_model_path = f'training_runs/pseudo_iter_{iteration}/weights/best.pt'
model = YOLO(trained_model_path)

# ===========================
# SAVE PSEUDO-LABELS (YOLO format)
# ===========================
def save_pseudo_labels(results, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    for result in results:
        base = os.path.splitext(os.path.basename(result.path))[0]
        save_path = os.path.join(save_dir, base + '.txt')

        img_w, img_h = Image.open(result.path).size

        with open(save_path, 'w') as f:
            if result.masks is not None:
                for i, mask in enumerate(result.masks.xy):
                    cls = int(result.boxes.cls[i].item())
                    norm_coords = [
                        f"{x / img_w:.6f} {y / img_h:.6f}"
                        for x, y in mask
                    ]
                    f.write(f"{cls} " + " ".join(norm_coords) + "\n")

# ===========================
# MERGE LABELS
# ===========================

def yolo_poly_to_mask(yolo_poly, img_w, img_h):
    """
    Convert YOLO polygon (normalized coords) to binary mask.
    yolo_poly: list of floats [x1, y1, x2, y2, ..., xn, yn], normalized (0-1)
    """
    points = np.array(yolo_poly).reshape(-1, 2)
    points[:, 0] *= img_w
    points[:, 1] *= img_h
    points = points.astype(np.int32)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask

def mask_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0
    return intersection / union

def parse_yolo_label_file(label_path):
    """
    Parses YOLO polygon labels file:
    each line: <class> x1 y1 x2 y2 ... xn yn (all normalized)
    Returns list of dicts: {cls: int, poly: [floats]}
    """
    polygons = []
    if not os.path.exists(label_path):
        return polygons
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                # Invalid polygon line
                continue
            cls = int(parts[0])
            poly = list(map(float, parts[1:]))
            polygons.append({'cls': cls, 'poly': poly})
    return polygons

def write_yolo_label_file(polygons, save_path):
    """
    Write list of polygon dicts to YOLO format file
    """
    with open(save_path, 'w') as f:
        for p in polygons:
            line = str(p['cls']) + ' ' + ' '.join(f"{x:.6f}" for x in p['poly']) + '\n'
            f.write(line)

def merge_labels(image_dir, real_label_dir, pseudo_label_dir, merged_label_dir):
    os.makedirs(merged_label_dir, exist_ok=True)
    for img_path in glob(os.path.join(image_dir, '*.jpg')):
        base = os.path.splitext(os.path.basename(img_path))[0]
        real = os.path.join(real_label_dir, f'{base}.txt')
        pseudo = os.path.join(pseudo_label_dir, f'{base}.txt')
        merged = os.path.join(merged_label_dir, f'{base}.txt')

        with open(merged, 'w') as out_f:
            if os.path.exists(real):
                with open(real, 'r') as in_f:
                    out_f.write(in_f.read())
            if os.path.exists(pseudo):
                with open(pseudo, 'r') as in_f:
                    out_f.write(in_f.read())

# Instead of merging, copy pseudo labels to merged_labels for next iteration
def prepare_next_labels(pseudo_label_dir, merged_label_dir):
    os.makedirs(merged_label_dir, exist_ok=True)
    for pseudo_file in glob(os.path.join(pseudo_label_dir, '*.txt')):
        base = os.path.basename(pseudo_file)
        dest = os.path.join(merged_label_dir, base)
        # Overwrite or copy pseudo labels directly
        with open(pseudo_file, 'r') as src_f, open(dest, 'w') as dst_f:
            dst_f.write(src_f.read())

def merge_labels_with_iou_filter(image_dir, gt_label_dir, pseudo_label_dir, merged_label_dir, iou_thresh=IOU_THRESHOLD):
    os.makedirs(merged_label_dir, exist_ok=True)
    for img_path in glob(os.path.join(image_dir, '*.jpg')):
        base = os.path.splitext(os.path.basename(img_path))[0]
        gt_path = os.path.join(gt_label_dir, f'{base}.txt')
        pseudo_path = os.path.join(pseudo_label_dir, f'{base}.txt')
        merged_path = os.path.join(merged_label_dir, f'{base}.txt')

        # Load image size
        img = Image.open(img_path)
        img_w, img_h = img.size

        # Load polygons
        gt_polys = parse_yolo_label_file(gt_path)
        pseudo_polys = parse_yolo_label_file(pseudo_path)

        # Convert GT polygons to masks
        gt_masks = [yolo_poly_to_mask(p['poly'], img_w, img_h) for p in gt_polys]

        filtered_pseudo_polys = []
        for p_poly in pseudo_polys:
            p_mask = yolo_poly_to_mask(p_poly['poly'], img_w, img_h)

            # Check IoU against all GT masks
            ious = [mask_iou(p_mask, gt_mask) for gt_mask in gt_masks] if gt_masks else []
            max_iou = max(ious) if ious else 0

            if max_iou < iou_thresh:
                filtered_pseudo_polys.append(p_poly)
            else:
                # print(f"Filtered pseudo polygon with IoU={max_iou:.2f} to GT")
                pass

        # Merge GT + filtered pseudo
        merged_polys = gt_polys + filtered_pseudo_polys

        # Write merged labels
        write_yolo_label_file(merged_polys, merged_path)

        print(f"Merged {base}: GT={len(gt_polys)} + Pseudo kept={len(filtered_pseudo_polys)} -> Total={len(merged_polys)}")

    print("Merging with IoU filtering done.")

# ===========================
# PROCESS BOTH TRAIN & VAL
# ===========================


for split_name, paths in splits.items():
    print(f"🔍 Generating pseudo-labels for {split_name} set...")
    results = model.predict(source=paths["images"], conf=conf_threshold, stream=True, save=False)
    save_pseudo_labels(results, paths["pseudo_labels"])

    print(f"📦 Merging labels for {split_name} set...")
    merge_labels_with_iou_filter(paths["images"], paths["labels"], paths["pseudo_labels"], paths["merged_labels"])

print("✅ All done. Update your dataset.yaml to point to ./Label_Pseudo/merged_labels/<train|val> for next iteration.")
