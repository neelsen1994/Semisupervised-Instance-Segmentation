import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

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

# Main function to visualize segmentation
def main():
    # Loop through the labels and draw segmentation
    #if not os.path.exists(image_path):
    #    raise FileNotFoundError(f"Image file does not exist: {image_path}")
    labels_dir = './tmp/merged_labels/train'   #'./tmp/merged_labels/train' #'./tmp/pseudo_labels/train' #'./Dataset/train/labels'
    images_dir = './Dataset/train/images'  # change this to wherever your images are stored
    
    for label_file in os.listdir(labels_dir):
        if label_file.endswith('.txt'):
            label_path = os.path.join(labels_dir, label_file)
            base_name = os.path.splitext(label_file)[0]
            image_path = os.path.join(images_dir, base_name + '.jpg')
    
            if os.path.exists(image_path):
                print(f"Visualizing {image_path}")
                draw_segmentation(image_path, label_path)
            else:
                print(f"Skipping {label_file}: No corresponding image found at {image_path}")
        
        #image_path = "./kolmans/e3/inbox/weigh-close/2024-08-16-07_29_46.jpg"
        #label_path = "./tmp/labels/2024-08-16-07_29_46.txt"
        #draw_segmentation(image_path, label_path)


if __name__ == '__main__':
    main()