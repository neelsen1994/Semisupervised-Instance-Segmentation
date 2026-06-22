from ultralytics import YOLO

# Load your trained model
model = YOLO('./training_runs/pseudo_iter_13/weights/best.pt')

# Perform tracking on your source
results = model.track(source='./video_21.mp4')

# Save track IDs to .txt file
with open('tracks.txt', 'w') as f:
    for result in results:
        # Each result contains boxes with .id attribute for track IDs
        for box in result.boxes:
            track_id = box.id
            bbox = box.xyxy
            conf = box.conf
            cls = box.cls
            f.write(f"{track_id} {' '.join(map(str, bbox.cpu().numpy()))} {conf} {cls}\n")