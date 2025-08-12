import os
import shutil
import random

# Paths
images_dir = './kolmans/e3/inbox/weigh-close'
labels_dir = './tmp/labels'
dataset_dir = './Dataset'

# Output folders
splits = ['train', 'valid', 'test']
for split in splits:
    os.makedirs(os.path.join(dataset_dir, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, split, 'labels'), exist_ok=True)

# Collect all images
images = [f for f in os.listdir(images_dir) if f.lower().endswith('.jpg')]
images.sort()  # Optional: ensure consistent order

# Shuffle
random.seed(42)  # For reproducibility
random.shuffle(images)

# Calculate split sizes
total = len(images)
train_count = int(total * 0.8)
valid_count = int(total * 0.1)

# Split data
train_files = images[:train_count]
valid_files = images[train_count:train_count + valid_count]
test_files = images[train_count + valid_count:]

# Function to move files
def move_files(file_list, split_name):
    for img_file in file_list:
        label_file = os.path.splitext(img_file)[0] + '.txt'
        
        # Source paths
        img_src = os.path.join(images_dir, img_file)
        label_src = os.path.join(labels_dir, label_file)
        
        # Destination paths
        img_dst = os.path.join(dataset_dir, split_name, 'images', img_file)
        label_dst = os.path.join(dataset_dir, split_name, 'labels', label_file)
        
        # Move image
        if os.path.exists(img_src):
            shutil.move(img_src, img_dst)
        
        # Move label if exists
        if os.path.exists(label_src):
            shutil.move(label_src, label_dst)

# Move files to respective folders
move_files(train_files, 'train')
move_files(valid_files, 'valid')
move_files(test_files, 'test')

print(f"Dataset split completed: {len(train_files)} train, {len(valid_files)} valid, {len(test_files)} test.")
