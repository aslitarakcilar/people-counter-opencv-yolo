# Real-Time People Counter with YOLOv8

A compact, portfolio-ready computer vision project that uses Python, OpenCV, and YOLOv8 to detect and count visible people in real time from a webcam or video input.

---

## Features

- Uses webcam or video file as input
- Detects only people and ignores all other object classes
- Draws bounding boxes around detected people
- Displays a readable **Person** label with confidence score
- Shows the number of people currently visible in the frame
- Displays real-time FPS and a quit hint on screen
- Exits cleanly when you press `q`
- Resizes frames before inference for improved performance
- Handles webcam and runtime errors gracefully
- Clean and modular implementation for easy understanding

---

## Tech Stack

- Python
- OpenCV
- Ultralytics YOLOv8 (`yolov8n.pt`)

---

## Project Structure

```text
people-counter-opencv-yolo/
├── main.py
├── README.md
├── requirements.txt
└── demo.mp4
```

---

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

```bash
python3 main.py
```

> On first run, the YOLOv8 model (`yolov8n.pt`) will be downloaded automatically.

---

## Demo

A short demo video is included in the repository:

👉 `demo.mp4`

*(You can replace this with a GIF later for better visualization.)*

---

## How It Works

- Captures frames from webcam or video
- Resizes frames for faster processing
- Runs YOLOv8 inference on each frame
- Filters detections to the **person** class only
- Draws bounding boxes and confidence scores
- Calculates and displays FPS
- Counts the number of people visible in the current frame

---

## Why This Project Matters

- Demonstrates real-time object detection using YOLOv8
- Shows practical usage of OpenCV for video processing
- Implements performance tracking with FPS calculation
- Designed as a clean, interview-ready portfolio project

---

## CV-Ready Description

Built a real-time people counting system using Python, OpenCV, and YOLOv8, processing live webcam/video input with person-only detection, bounding box visualization, confidence scoring, and FPS monitoring in a clean, modular pipeline.
