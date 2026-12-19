# Workout Analyzer
An object detection AI project that uses the YOLO26 model and OpenCV to analyze a person's workouts live

## Tech Stack
- Programming Language: Python
- Computer Vision Library: OpenCV
- Object Detection Model: yolo26x-pose

## Features
- Real-time pose estimation using a webcam
- Keypoints for detected objects
- Live FPS counter
- Automatic hardware selection: CUDA if GPU is available, CPU if not
- Exercise detection
- Rep counter

## Exercises
The implemented exercises are:
- Squats
- Bicep Curls

## How to Run
### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Script
```bash
python detect_object_pose.py
```

A window will open showing your connected webcam feed and the YOLO26 model's inference results. Press the Esc button to close the window and end the program.
