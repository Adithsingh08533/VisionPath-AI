from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import cv2
import time
import pyttsx3
from ultralytics import YOLO
import threading
import queue
import base64
import numpy as np
from io import BytesIO
import os

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

# Change to script directory to ensure relative paths work
os.chdir(BASE_DIR)

# Debug: Print paths to verify they're correct
print(f"[DEBUG] BASE_DIR: {BASE_DIR}")
print(f"[DEBUG] TEMPLATE_DIR: {TEMPLATE_DIR}")
print(f"[DEBUG] STATIC_DIR: {STATIC_DIR}")
print(f"[DEBUG] Current working directory: {os.getcwd()}")
print(f"[DEBUG] Templates exist: {os.path.exists(TEMPLATE_DIR)}")
print(f"[DEBUG] index.html exists: {os.path.exists(os.path.join(TEMPLATE_DIR, 'index.html'))}")

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
CORS(app)

# ------------------ Setup ------------------
# Expanded object detection including furniture and obstacles
# Note: YOLO COCO dataset includes these classes. "Tree" is not in COCO, but "potted plant" can represent small trees/plants
DANGEROUS_CLASSES = [
    "person", "car", "bus", "truck", "motorcycle", "bicycle",
    "chair", "couch", "potted plant", "bed", "bench", "dining table",
    "tv", "laptop", "sink", "refrigerator", "toilet", "umbrella",
    "backpack", "handbag", "suitcase", "fire hydrant", "stop sign"
]

# Object categories for different alert thresholds
LARGE_VEHICLES = ["car", "bus", "truck"]  # Need alerts from far away
MEDIUM_VEHICLES = ["motorcycle"]  # Moderate distance alerts
OBSTACLES = ["chair", "couch", "bed", "bench", "dining table", "refrigerator", "toilet", 
             "fire hydrant", "stop sign"]  # Furniture/obstacles
SMALL_OBJECTS = ["person", "bicycle", "potted plant", "tv", "laptop", "sink", 
                 "umbrella", "backpack", "handbag", "suitcase"]  # Close range alerts

model = YOLO("yolov8n.pt")
engine = pyttsx3.init()
engine.setProperty("rate", 160)
engine.setProperty("volume", 0.9)

# Global state
alert_queue = queue.Queue()
camera = None
is_running = False

# Alert / environment configuration
alert_mode = "english"  # or "sound" (used by frontend for persistence only)
environment_mode = "outdoor"  # "indoor", "outdoor", or "auto"

# Per-object-type cooldown
COOLDOWN_MAP = {
    "large_vehicle": 2.0,   # alert faster
    "medium_vehicle": 3.0,
    "small_object": 5.0,    # slower alerts for furniture / small obstacles
}

# Track last alert time per object category
last_alert_times = {
    "large_vehicle": 0.0,
    "medium_vehicle": 0.0,
    "small_object": 0.0,
}

# Simple tracking state to estimate approach speed
# key: (label, direction) -> {"distance": float, "time": float}
object_track_state = {}

# ------------------ Helper Functions ------------------

def estimate_distance(box_height, frame_height):
    """Estimate distance based on bounding box height"""
    if box_height == 0:
        return 999
    return (frame_height / box_height) * 0.5

def get_object_category(label):
    """Categorize object by size/danger level"""
    if label in LARGE_VEHICLES:
        return "large_vehicle"
    elif label in MEDIUM_VEHICLES:
        return "medium_vehicle"
    elif label in SMALL_OBJECTS:
        return "small_object"
    else:
        return "small_object"  # Default to small object

def danger_level(distance, object_category):
    """
    Determine danger level based on distance and object category.
    Larger vehicles need alerts from much farther away.
    
    Thresholds:
    - Large vehicles (car, bus, truck): HIGH < 25m, MEDIUM < 45m
    - Medium vehicles (motorcycle): HIGH < 15m, MEDIUM < 30m
    - Small objects (person, bicycle): HIGH < 1.5m, MEDIUM < 3m
    """
    if object_category == "large_vehicle":
        # Large vehicles: alert from far away (they're fast and dangerous)
        if distance < 25:
            return "HIGH"
        elif distance < 45:
            return "MEDIUM"
        else:
            return "LOW"
    elif object_category == "medium_vehicle":
        # Medium vehicles: moderate distance alerts
        if distance < 15:
            return "HIGH"
        elif distance < 30:
            return "MEDIUM"
        else:
            return "LOW"
    else:  # small_object
        # Small objects: close range alerts (current behavior)
        if distance < 1.5:
            return "HIGH"
        elif distance < 3:
            return "MEDIUM"
        else:
            return "LOW"

def get_direction(x1, x2, frame_width):
    """Get direction of object relative to frame"""
    center_x = (x1 + x2) / 2
    if center_x < frame_width / 3:
        return "left"
    elif center_x < 2 * frame_width / 3:
        return "center"
    else:
        return "right"

def compute_priority(level, object_category, speed_mps):
    """
    Compute a numeric priority score for a detected object.
    Higher score = higher priority for alerts.
    Priority factors in:
    - Danger level (HIGH/MEDIUM/LOW)
    - Object type (vehicles > small objects)
    - Approach speed (faster objects are more dangerous)
    - Environment context (outdoor = prioritize vehicles, indoor = prioritize obstacles)
    """
    level_factor = {"LOW": 1.0, "MEDIUM": 2.0, "HIGH": 3.0}.get(level, 1.0)
    type_factor = {
        "large_vehicle": 3.0,
        "medium_vehicle": 2.0,
        "small_object": 1.0,
    }.get(object_category, 1.0)

    # Normalizing speed (meters per second) 
    speed = max(0.0, float(speed_mps or 0.0))
    speed_factor = 1.0 + min(speed, 10.0) / 5.0  # 1.0–3.0

    # Environment context adjustment
    env_factor = 1.0
    if environment_mode == "outdoor":
        # Outdoors: prioritize vehicles more
        if object_category in ("large_vehicle", "medium_vehicle"):
            env_factor = 1.3
    elif environment_mode == "indoor":
        # Indoors: slightly prioritize small/obstacle-type objects
        if object_category == "small_object":
            env_factor = 1.3

    return level_factor * type_factor * speed_factor * env_factor


def process_frame(frame):
    """Process a single frame and return detection results"""
    results = model(frame, verbose=False)
    frame_height, frame_width, _ = frame.shape
    
    detections = []
    current_time = time.time()
    
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        confidence = float(box.conf[0])
        
        if label in DANGEROUS_CLASSES and confidence > 0.5:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_height = y2 - y1
            distance = estimate_distance(box_height, frame_height)
            
            # Get object category and determine danger level
            object_category = get_object_category(label)
            level = danger_level(distance, object_category)
            direction = get_direction(x1, x2, frame_width)

            # Simple tracking-based speed estimation using previous distance
            track_key = (label, direction)
            prev_state = object_track_state.get(track_key)
            speed_mps = 0.0
            if prev_state:
                dt = current_time - prev_state["time"]
                if dt > 0:
                    # Positive speed means object is getting closer
                    speed_mps = max(0.0, (prev_state["distance"] - distance) / dt)
            # Update track state
            object_track_state[track_key] = {"distance": distance, "time": current_time}

            # Compute priority score for this detection
            priority_score = compute_priority(level, object_category, speed_mps)

            detections.append({
                "label": label,
                "distance": round(distance, 2),
                "level": level,
                "direction": direction,
                "confidence": round(confidence, 2),
                "bbox": [x1, y1, x2, y2],
                "category": object_category,
                "speed": round(speed_mps, 2),
                "priority": round(priority_score, 2),
            })

    # ---------------- Priority-based alert selection ----------------
    # Only raise alert for the single highest-priority object at a time
    if detections:
        # Pick detection with maximum priority score
        best_detection = max(detections, key=lambda d: d.get("priority", 0.0))
        category = best_detection["category"]
        level = best_detection["level"]
        direction = best_detection["direction"]
        label = best_detection["label"]

        # Should we alert for this detection?
        should_alert = False
        if category == "large_vehicle":
            # For large vehicles, alert on HIGH and MEDIUM
            should_alert = level in ("HIGH", "MEDIUM")
        else:
            # For other objects, alert only on HIGH
            should_alert = level == "HIGH"

        if should_alert:
            last_time_for_category = last_alert_times.get(category, 0.0)
            cooldown = COOLDOWN_MAP.get(category, 4.0)

            if current_time - last_time_for_category > cooldown:
                # Create appropriate alert message based on object type and danger level.
                # Keep English messages compatible with the existing frontend parsing.
                if category == "large_vehicle":
                    if level == "HIGH":
                        # High danger, very close / approaching fast
                        alert_message = f"Large vehicle very close on your {direction}. Please stop."
                    else:  # MEDIUM
                        alert_message = f"Large vehicle approaching from your {direction}. Be cautious."
                elif category == "medium_vehicle":
                    alert_message = f"Motorcycle very close on your {direction}. Please stop."
                else:  # small_object and furniture / obstacles
                    alert_message = f"{label} very close on your {direction}. Please stop."

                alert_queue.put(alert_message)
                last_alert_times[category] = current_time

    return detections

def generate_frames():
    """
    Generate video frames with object detection.

    Important:
    - The generator keeps running and always yields frames to keep the stream alive.
    - When `is_running` is False, we still capture and send frames (without processing),
      so the camera feed is always visible.
    """
    global camera, is_running

    while True:
        # Lazily (re)open camera when needed
        if camera is None or not camera.isOpened():
            try:
                camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not camera.isOpened():
                    # Try alternative camera index
                    camera = cv2.VideoCapture(1)
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            except Exception as e:
                print(f"Camera initialization error: {e}")
                time.sleep(1)
                continue

        ret, frame = camera.read()
        if not ret:
            # Try to reopen camera on failure
            try:
                if camera:
                    camera.release()
            except:
                pass
            camera = None
            time.sleep(0.5)
            continue

        # Process frame only if detection is active
        if is_running:
            detections = process_frame(frame)

            # Draw detections on frame (visual aid for sighted helpers)
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                level = det["level"]
                color = (0, 0, 255) if level == "HIGH" else (0, 255, 255) if level == "MEDIUM" else (0, 255, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{det['label']} | {det['level']} | {det['direction']}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
        else:
            # When not running, show a simple "Ready" overlay
            cv2.putText(
                frame,
                "Ready - Press Start to begin detection",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (100, 100, 100),
                2,
            )

        # Always encode and yield frame to keep stream alive
        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

def audio_worker():
    """Background worker for text-to-speech"""
    while True:
        try:
            message = alert_queue.get(timeout=1)
            if message:
                engine.say(message)
                engine.runAndWait()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Audio error: {e}")

# Start audio worker thread
audio_thread = threading.Thread(target=audio_worker, daemon=True)
audio_thread.start()

# ------------------ Routes ------------------

@app.route('/')
def index():
    """Main page"""
    # Additional debug check
    template_path = os.path.join(TEMPLATE_DIR, 'index.html')
    if not os.path.exists(template_path):
        print(f"[ERROR] Template not found at: {template_path}")
        print(f"[ERROR] Current working directory: {os.getcwd()}")
        print(f"[ERROR] __file__ location: {__file__}")
        return f"Template not found. Looking for: {template_path}", 500
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/set_alert_mode', methods=['POST'])
def set_alert_mode():
    """
    Persist the user's preferred alert mode.
    Frontend is responsible for actually playing voice / beeps.
    """
    global alert_mode
    try:
        data = request.get_json(force=True, silent=True) or {}
        mode = data.get("mode", "english")
    except Exception:
        mode = "english"

    if mode not in ("english", "sound"):
        mode = "english"

    alert_mode = mode
    return jsonify({"mode": alert_mode})


@app.route('/get_alert_mode', methods=['GET'])
def get_alert_mode():
    """Return the current alert mode for frontend initialization."""
    return jsonify({"mode": alert_mode})


@app.route('/set_environment', methods=['POST'])
def set_environment():
    """
    Set the current environment context.
    Options: "indoor", "outdoor", "auto".
    """
    global environment_mode
    try:
        data = request.get_json(force=True, silent=True) or {}
        mode = data.get("mode", "outdoor")
    except Exception:
        mode = "outdoor"

    if mode not in ("indoor", "outdoor", "auto"):
        mode = "outdoor"

    environment_mode = mode
    return jsonify({"mode": environment_mode})


@app.route('/get_environment', methods=['GET'])
def get_environment():
    """Return the current environment context."""
    return jsonify({"mode": environment_mode})


@app.route('/sos', methods=['POST'])
def sos():
    """
    Emergency SOS endpoint.
    In a real deployment this could trigger calls, SMS, or notify caregivers.
    For now we simply acknowledge the request on the server.
    """
    print("[SOS] Emergency assistance requested from client.")
    return jsonify({"status": "received"})

@app.route('/start', methods=['POST'])
def start_detection():
    """Start object detection"""
    global is_running
    is_running = True
    return jsonify({"status": "started"})

@app.route('/stop', methods=['POST'])
def stop_detection():
    """Stop object detection"""
    global is_running, camera
    is_running = False
    # We keep the video stream alive in generate_frames(), so we do not
    # release the camera here. It will be reused on next start.
    return jsonify({"status": "stopped"})

@app.route('/status', methods=['GET'])
def get_status():
    """Get current detection status"""
    return jsonify({"running": is_running})

@app.route('/get_alert', methods=['GET'])
def get_alert():
    """Get next alert message (for web audio)"""
    try:
        message = alert_queue.get_nowait()
        return jsonify({"alert": message})
    except queue.Empty:
        return jsonify({"alert": None})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)

