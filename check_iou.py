import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from PIL import Image
from shapely.geometry import Polygon

IOU_THRESHOLD = 0.7

def draw_segmentation(image_path, label_path):
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    # Load label file
    with open(label_path, 'r') as f:
        lines = f.read().strip().splitlines()

    for line in lines:
        parts = list(map(float, line.strip().split()))
        class_id = int(parts[0])
        polygon_points = parts[1:]  # All remaining points are polygon coords

        # Convert normalized polygon points to pixel coordinates
        polygon = []
        for i in range(0, len(polygon_points), 2):
            x = int(polygon_points[i] * width)
            y = int(polygon_points[i+1] * height)
            polygon.append((x, y))

        # Draw polygon
        cv2.polylines(image, [np.array(polygon, np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)

        # Draw bounding box around polygon
        poly_array = np.array(polygon)
        x1, y1 = np.min(poly_array, axis=0)
        x2, y2 = np.max(poly_array, axis=0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=1)

        # Put class id label
        cv2.putText(image, f'Class {class_id}', (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # Show image with matplotlib
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.axis('off')
    plt.show()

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

def main():
    # Paths
    image_dir = './Dataset/train/images'
    gt_label_dir = './Dataset/train/labels'
    pseudo_label_dir = './tmp/pseudo_labels/train'
    merged_label_dir = './tmp/merged_labels/train'

    os.makedirs(merged_label_dir, exist_ok=True)

    iou_thresh = IOU_THRESHOLD

    # Process each image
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
            print("IOUS----", ious)
            max_iou = max(ious) if ious else 0

            if max_iou < iou_thresh:
                filtered_pseudo_polys.append(p_poly)
            else:
                # print(f"Filtered pseudo polygon with IoU={max_iou:.2f} to GT")
                pass
        label_path = merged_path

        if os.path.exists(img_path):
            print(f"Visualizing {img_path}")
            draw_segmentation(img_path, label_path)
        else:
            print(f"Skipping: No corresponding image found at {img_path}")

        # Merge GT + filtered pseudo
        #merged_polys = gt_polys + filtered_pseudo_polys

        # Write merged labels
        #write_yolo_label_file(merged_polys, merged_path)

        print(f"Merged {base}: GT={len(gt_polys)} + Pseudo kept={len(filtered_pseudo_polys)}")


if __name__ == "__main__":
    main()