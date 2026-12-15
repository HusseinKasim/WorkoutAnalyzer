import cv2
from ultralytics import YOLO
import torch

# Use YOLO26x model
MODEL="yolo26x-pose.pt"

# Load a COCO-pretrained object detection model
model = YOLO(MODEL)

# Get available device
def get_device():
    # Enable CUDA if possible
    if torch.cuda.is_available():
       return 0
    return "cpu"

try:
    # Set available device
    DEVICE=get_device()

    # Start webcam stream
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        exit()

    while True:
        # Read webcam stream
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # Inference on webcam feed
        results = model.predict(frame, device=DEVICE, conf=0.50, verbose=False)

        # Disply class label, box, and confidence scores on frame
        annotated_frame = results[0].plot(boxes=False)

        # Calculate FPS
        total_inference_time = results[0].speed['preprocess'] + results[0].speed['inference'] + results[0].speed['postprocess']
        fps = 1000/total_inference_time

        # Show frame
        cv2.putText(annotated_frame, "FPS: " + f"{fps:.1f}", (0,30), cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(255,255,255), thickness=2)
        cv2.putText(annotated_frame, "Device: " + f'{"GPU" if DEVICE==0 else "CPU"}', (180,30), cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(255,255,255), thickness=2)
        cv2.imshow("Webcam Stream", annotated_frame)

        # Press Esc to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('\x1b'):
            break

        # Press X on window to close the window
        if cv2.getWindowProperty("Webcam Stream", cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    # Release the video capture object and close all windows
    cap.release()
    cv2.destroyAllWindows()


