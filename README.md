# Real-Time People Counter with YOLOv8

A compact, portfolio-ready computer vision project that uses Python, OpenCV, and YOLOv8 to detect and count visible people in real time from a webcam feed.

## Features

- Uses your webcam as the live video source
- Detects only people and ignores all other object classes
- Draws bounding boxes around detected people
- Displays a readable `Person` label with confidence score
- Shows the number of people currently visible in the current frame
- Displays FPS and a quit hint on screen
- Exits cleanly when you press `q`
- Resizes frames before inference for smoother real-time performance
- Handles webcam opening errors gracefully
- Keeps the implementation simple and interview-friendly

## Tech Stack

- Python
- OpenCV
- Ultralytics YOLOv8 (`yolov8n.pt`)

## Project Structure

```text
people-counter-opencv-yolo/
├── main.py
├── README.md
└── requirements.txt
```

## Installation

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the required libraries:

```bash
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

3. When prompted, allow Terminal or your IDE to access the camera in macOS System Settings.

## How to Run

```bash
python3 main.py
```

The first run may download the pretrained `yolov8n.pt` model automatically.

## Demo

Add a short screen recording or GIF here to showcase the live detections, people count, and FPS overlay.

## How It Works

1. The application opens the default webcam using OpenCV.
2. Each frame is resized to a smaller resolution for faster inference.
3. The resized frame is passed to the pretrained YOLOv8 nano model.
4. The inference step is limited to the `person` class only.
5. Bounding boxes, confidence labels, people count, and FPS are drawn on the output frame.
6. The count reflects how many people are visible in the current frame only.
7. Press `q` to close the application.

## Why This Project Matters

- Demonstrates practical real-time object detection with live webcam input
- Shows how to build a clean, focused computer vision project without unnecessary complexity
- Makes a strong student portfolio project because the code is easy to explain in interviews

## CV-Ready Description

Built a real-time people counting system using Python, OpenCV, and YOLOv8 on macOS, with webcam-based person detection, confidence-scored bounding boxes, current-frame people counting, and live FPS display in a clean, modular implementation.
