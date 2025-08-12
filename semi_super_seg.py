import os
from ultralytics import YOLO
from glob import glob
from PIL import Image

# ===========================
# CONFIGURATION
# ===========================
dataset_yaml_path = './Dataset/data.yaml'  # Update this to your real YAML file
trained_model_name = 'yolov8n-seg.pt'
conf_threshold = 0.5
epochs = 2
iteration = 1

# Paths for both train and val sets
splits = {
    "train": {
        "images": "./Dataset/train/images",
        "labels": "./Dataset/train/labels",
        "pseudo_labels": "./tmp/pseudo_labels/train",
        "merged_labels": "./tmp/merged_labels/train"
    },
    "val": {
        "images": "./Dataset/valid/images",
        "labels": "./Dataset/valid/labels",
        "pseudo_labels": "./tmp/pseudo_labels/val",
        "merged_labels": "./tmp/merged_labels/val"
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
    imgsz=640,
    project='training_runs',
    name=f'pseudo_iter_{iteration}'
)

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

# ===========================
# PROCESS BOTH TRAIN & VAL
# ===========================
for split_name, paths in splits.items():
    print(f"🔍 Generating pseudo-labels for {split_name} set...")
    results = model.predict(source=paths["images"], conf=conf_threshold, save=False)
    save_pseudo_labels(results, paths["pseudo_labels"])

    print(f"📦 Merging labels for {split_name} set...")
    merge_labels(paths["images"], paths["labels"], paths["pseudo_labels"], paths["merged_labels"])

print("✅ All done. Update your dataset.yaml to point to ./tmp/merged_labels/<train|val> for next iteration.")
