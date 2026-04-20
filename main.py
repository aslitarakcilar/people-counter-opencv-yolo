import time

import cv2
from ultralytics import YOLO


PERSON_CLASS_ID = 0
MODEL_PATH = "yolov8n.pt"
WINDOW_NAME = "Real-Time People Counter"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
BOX_COLOR = (0, 255, 0)
LABEL_BG_COLOR = (0, 255, 0)
LABEL_TEXT_COLOR = (0, 0, 0)
OVERLAY_TEXT_COLOR = (255, 255, 255)
OVERLAY_HINT_COLOR = (200, 200, 200)


def load_model(model_path: str) -> YOLO:
    """Load and lightly optimize a pretrained YOLOv8 model."""
    model = YOLO(model_path)
    model.fuse()
    return model


def open_webcam(camera_index: int = 0) -> cv2.VideoCapture:
    """Open the webcam and raise a clear error if it fails."""
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open the webcam. Please check camera permissions and try again."
        )

    return cap


def resize_frame(frame, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT):
    """Resize the frame before inference for more stable real-time performance."""
    return cv2.resize(frame, (width, height))


def detect_people(model: YOLO, frame):
    """Run YOLOv8 inference and keep only person detections."""
    results = model.predict(
        source=frame,
        classes=[PERSON_CLASS_ID],
        verbose=False,
        imgsz=640,
    )
    detections = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0].item())

            detections.append(
                {
                    "box": (x1, y1, x2, y2),
                    "confidence": confidence,
                }
            )

    return detections


def draw_label(frame, text: str, x: int, y: int):
    """Draw a readable label with a filled background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    padding = 6

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    label_x = max(x, 0)
    label_bottom = max(y, text_height + baseline + (padding * 2))
    label_top = label_bottom - text_height - baseline - (padding * 2)
    label_right = label_x + text_width + (padding * 2)
    text_x = label_x + padding
    text_y = label_bottom - baseline - padding

    cv2.rectangle(
        frame,
        (label_x, label_top),
        (label_right, label_bottom),
        LABEL_BG_COLOR,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (text_x, text_y),
        font,
        font_scale,
        LABEL_TEXT_COLOR,
        thickness,
    )


def draw_detections(frame, detections):
    """Draw bounding boxes and labels for each detected person."""
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        confidence = detection["confidence"]
        label = f"Person {confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
        draw_label(frame, label, x1, y1)


def draw_overlay(frame, people_count: int, fps: float):
    """Display the current people count and FPS on the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (250, 95), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    cv2.putText(
        frame,
        f"People Count: {people_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        OVERLAY_TEXT_COLOR,
        2,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        OVERLAY_TEXT_COLOR,
        2,
    )
    cv2.putText(
        frame,
        "Press Q to Quit",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        OVERLAY_HINT_COLOR,
        2,
    )


def calculate_fps(previous_time: float):
    """Calculate FPS using the time between consecutive frames."""
    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 1e-6)
    return fps, current_time


def run_people_counter():
    """Main application loop for webcam-based people detection and counting."""
    model = load_model(MODEL_PATH)

    try:
        cap = cv2.VideoCapture("demo.mp4")
    except RuntimeError as error:
        print(f"Error: {error}")
        return

    

    previous_time = time.time()

    while True:
        success, frame = cap.read()

        if not success:
            print("Error: Failed to read a frame from the webcam.")
            break

        resized_frame = resize_frame(frame)
        detections = detect_people(model, resized_frame)
        people_count = len(detections)

        fps, previous_time = calculate_fps(previous_time)

        draw_detections(resized_frame, detections)
        draw_overlay(resized_frame, people_count, fps)

        cv2.imshow(WINDOW_NAME, resized_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_people_counter()
