import cv2

from ultralytics import solutions

cap = cv2.VideoCapture("./video_21.mp4")
assert cap.isOpened(), "Error reading video file"

# Video writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
video_writer = cv2.VideoWriter("instance-segmentation13.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# Set quality parameters (for some codecs)
video_writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 100) 

# Init InstanceSegmentation
isegment = solutions.InstanceSegmentation(
    show=False,  # display the output
    model="./training_runs/pseudo_iter_13/weights/best.pt",  # model="yolo11n-seg.pt" for object segmentation using YOLO11.
    conf=0.4,  # confidence threshold (0-1)
)

# Process video
while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("Video frame is empty or processing is complete.")
        break
    
    results = isegment(im0)
    video_writer.write(results.plot_im)

cap.release()
video_writer.release()
cv2.destroyAllWindows()