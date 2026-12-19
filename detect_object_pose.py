import cv2
from ultralytics import YOLO
import torch
import exercises.bicep_curls as bicep_curls

# Use YOLO26x model
MODEL="yolo26x-pose.pt"

rep_counter = 0
state = "UP"

# Load a COCO-pretrained object detection model
model = YOLO(MODEL)

# Get available device
def get_device():
    # Enable CUDA if possible
    if torch.cuda.is_available():
       return 0
    return "cpu"

# Build CV window
def build_cv_window(results, rep_counter):
    # Disply class label, box, and confidence scores on frame
    annotated_frame = results[0].plot(boxes=False)

    # Calculate FPS
    total_inference_time = results[0].speed['preprocess'] + results[0].speed['inference'] + results[0].speed['postprocess']
    fps = 1000/total_inference_time

    # Show frame
    cv2.putText(annotated_frame, "FPS: " + f"{fps:.1f}", (420,450), cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=(255,0,0), thickness=2)
    cv2.putText(annotated_frame, "Device: " + f'{"GPU" if DEVICE==0 else "CPU"}', (520,450), cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=(255,0,0), thickness=2)
    cv2.putText(annotated_frame, "Reps: " + f'{rep_counter}', (0,30), cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=(255,0,0), thickness=2)
    cv2.imshow("Webcam Stream", annotated_frame)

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
        results = model.predict(frame, device=DEVICE, conf=0.80, verbose=False)

        for result in results:
            # Calculate squats angles
            left_joint_angle, right_joint_angle = bicep_curls.get_bicep_curls(result)

        state, rep_counter = bicep_curls.calc_bicep_curl_reps(left_joint_angle, right_joint_angle, state, rep_counter)

        # Build the CV window
        build_cv_window(results, rep_counter)
        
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


