from collections import defaultdict
import os
import cv2
import time
import random
from matplotlib import cm
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("./training_runs/pseudo_iter_13/weights/best.pt")

# Open the video file
video_path = "./video_21.mp4"
video_out_path = os.path.join('.', 'out_1.mp4')
speed_video_out_path = os.path.join('.', 'speed_output.mp4')
trajectory_video_out_path = os.path.join('.', 'trajectory_output.mp4')
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(video_out_path, fourcc, fps, (frame_width, frame_height))
#speed_out = cv2.VideoWriter(speed_video_out_path, fourcc, fps, (frame_width + 60 + 60, frame_height))  # Adjust width for color bar
#trajectory_out = cv2.VideoWriter(trajectory_video_out_path, fourcc, fps, (frame_width, frame_height))

# Create directories for saving detections and tracking results
os.makedirs('tracking_results', exist_ok=True)
track_output_path = 'tracking_results/tracks_fb_1.txt'

# Initialize a blank image for the trajectories
trajectory_image = 255 * np.ones((frame_height, frame_width, 3), dtype=np.uint8)
speed_frame = 255 * np.ones((frame_height, frame_width, 3), dtype=np.uint8)

# To store the previous center points for each track
prev_centers = {}

# Create a colormap
cmap = cm.get_cmap('Reds')
norm = plt.Normalize(0, 30) 

# Store the track history
track_history = defaultdict(lambda: [])

colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for j in range(10)]

with open(track_output_path, 'w') as track_file:
    # Loop through the video frames
    while cap.isOpened():
        # Read a frame from the video
        success, frame = cap.read()
    
        if success:
            t1 = time.time()
            frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            # Run YOLO tracking on the frame, persisting tracks between frames
            results = model.track(frame, persist=True) #conf=0.3, iou=0.5,
            #print(results)
            # Get the boxes, classes, and track IDs
            boxes = results[0].boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            confs = results[0].boxes.conf.cpu().numpy()  # confidence scores
            track_ids = results[0].boxes.id.int().cpu().tolist()  # track IDs
            classes = results[0].boxes.cls.cpu().numpy().astype(int)  # class IDs

            if results[0].masks is not None:
                mask_polygons  = results[0].masks.xy  # list of [N, 2] arrays (polygon points)
            else:
                mask_polygons  = []
    
            # Annotate the frame manually
            for i, (box, conf, track_id, cls_id, mask) in enumerate(zip(boxes, confs, track_ids, classes, mask_polygons)):
                x1, y1, x2, y2 = map(int, box)
    
                # Save each tracked object to the tracks file in MOT format
                track_file.write(f"{frame_id},{track_id},{x1},{y1},{x2 - x1},{y2 - y1},{conf},1,1.0\n")
    
                # Define custom bbox color, thickness, and label size
                bbox_color = colors[track_id % len(colors)]  #(0, 255, 0) Green color for bounding box
                bbox_thickness = 3  # Thickness of bounding box lines
                label_font = cv2.FONT_HERSHEY_SIMPLEX
                label_font_scale = 0.75  # Smaller font size
                label_color = (255, 255, 255)  # White text
                label_thickness = 2
    
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, bbox_thickness)
    
                # Prepare the label text
                label = f"ID {track_id} | {conf:.2f}"
    
                # Draw the label
                label_size = cv2.getTextSize(label, label_font, label_font_scale, label_thickness)[0]
                label_bg_x1 = x1
                label_bg_y1 = y1 - label_size[1] - 10
                label_bg_x2 = x1 + label_size[0]
                label_bg_y2 = y1
    
                # Draw a filled rectangle for the label background
                cv2.rectangle(frame, (label_bg_x1, label_bg_y1), (label_bg_x2, label_bg_y2), bbox_color, -1)
    
                # Put the label text on top of the rectangle
                cv2.putText(frame, label, (x1, y1 - 5), label_font, label_font_scale, label_color, label_thickness)

                # === NEW: Draw polygonal mask if available ===
                if mask is not None:
                    polygon = np.array(mask, dtype=np.int32)
                    cv2.fillPoly(frame, [polygon], bbox_color)
            
                # Blend overlay with original frame (alpha controls transparency)
                #alpha = 0.4  # 0 = fully transparent, 1 = fully opaque
                #frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

                # Calculate the current center of the bounding box
                current_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
    
                # Update the previous center
                prev_centers[track_id] = current_center
    
                # Track the history of points
                x_center = (x1 + x2) // 2
                y_center = (y1 + y2) // 2
                track = track_history[track_id]
                track.append((x_center, y_center))
                if len(track) > 30:  # Retain history for the last 30 frames
                    track.pop(0)
    
                # Draw the tracking lines
                if len(track) > 1:
                    points = np.array(track, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [points], isClosed=False, color=(0, 0, 225), thickness=2)

            t2 = time.time()
            print("Total time taken per frame:", (t2-t1))

            out.write(frame)
            #speed_out.write(speed_frame_with_bar)  # Speed-based trajectory video with color bar
            #trajectory_out.write(trajectory_image) 
    
            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            # Break the loop if the end of the video is reached
            break

# Release the video capture object and close the display window
cap.release()
out.release()
#speed_out.release()
#trajectory_out.release()
cv2.destroyAllWindows()
