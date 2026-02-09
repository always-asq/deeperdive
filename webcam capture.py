import cv2
from ultralytics import YOLO
from collections import deque 
import time

# Load the YOLOv8 model (nano version for speed)
# model = YOLO('yolov8n.pt')
# 1. CHANGE: Load the EXPORTED OpenVINO model folder instead of .pt
# The 'task' argument helps avoid any ambiguity during loading
model = YOLO('yolo26n_openvino_model/', task='detect')
# Start capturing video
# next line for using internal camera 0 in laptop
# cap = cv2.VideoCapture(0)
# next line for using a phone as camera (using IP Webcam application on the mobile device)
cap = cv2.VideoCapture("http://192.168.137.66:8080/video")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print("Webcam could not be opened.")
    exit()

paused = False  # Flag to track pause state
# --- NEW: Smoothing Setup ---
# We store the durations of the last 30 frames
frame_times = deque(maxlen=30) 
prev_time = time.time()

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Calculate duration of the current frame
        current_time = time.time()
        frame_duration = current_time - prev_time
        prev_time = current_time
        
        # 2. Add to our sliding window
        frame_times.append(frame_duration)
        
        # 3. Calculate the average FPS from the window
        avg_duration = sum(frame_times) / len(frame_times)
        smooth_fps = 1 / avg_duration
        # Run inference with stream=True for better performance on video
        # results = model(frame, stream=True)
        results = model(frame, stream=True, device="intel:gpu")

        # Draw bounding boxes manually for each result
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])      # Box coordinates
                conf = float(box.conf[0])                   # Confidence
                cls = int(box.cls[0])                       # Class ID
                label = f"{model.names[cls]} {conf:.2f}"    # Class label

                if conf > 0.5:  # Only show if confidence > 50%
                    # Ypellow rectangle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                    # Yellow label
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 1)
        # Display the FPS on the frame (Top-left corner)
        fps_text = f"FPS: {int(smooth_fps)}"
        cv2.putText(frame, fps_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        # Show the output
        cv2.imshow("YOLOv8 Detection", frame)
    # --- NEW: KEYBOARD LOGIC ---
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'): # Quit
        break
    elif key == ord('p'): # Pause/Resume toggle
        paused = not paused
        if paused:
            print("Paused. Press 'p' again to resume.")

cap.release()
cv2.destroyAllWindows()