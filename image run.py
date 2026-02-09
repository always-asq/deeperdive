import cv2
import os
from ultralytics import YOLO
from pathlib import Path

# --- CONFIGURATION ---
# Path to your image folder
INPUT_FOLDER = 'images to YOLO/' 
MODEL_NAME = 'yolo26l.pt' 
EXPORT_DIR = 'yolo26l_openvino_model/'

# 1. Load and Export Model (if not already exported)
if not os.path.exists(EXPORT_DIR):
    print(f"Exporting {MODEL_NAME} to OpenVINO format...")
    base_model = YOLO(MODEL_NAME)
    base_model.export(format='openvino', dynamic=True)

# 2. Load the OpenVINO model specifically for the Intel GPU
model = YOLO(EXPORT_DIR, task='detect')

# 3. Get list of images
image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
image_files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(image_extensions)]

image_files = [f for f in image_files if '_detected' not in f]
print(f"Found {len(image_files)} images. Starting inference on Intel ARC GPU...")

for img_name in image_files:
    img_path = os.path.join(INPUT_FOLDER, img_name)
    frame = cv2.imread(img_path)
    
    if frame is None:
        continue

    # 4. Run Inference on Intel GPU
    # 'device="GPU"' or 'device="intel:gpu"' targets your ARC 140T
    results = model(frame, device="intel:gpu")

    # 5. Process Results
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = f"{model.names[cls]} {conf:.2f}"

            if conf > 0.5:
                # Draw Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                # Draw Label
                cv2.putText(frame, label, (x1 + 2, y1 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # 6. Handle File Naming & Saving
    # Splits 'image.jpg' into 'image' and '.jpg'
    file_stem = Path(img_name).stem
    file_ext = Path(img_name).suffix
    output_filename = f"{file_stem}_detected{file_ext}"
    output_path = os.path.join(INPUT_FOLDER, output_filename)

    cv2.imwrite(output_path, frame)
    print(f"Saved: {output_filename}")

print("Processing complete.")