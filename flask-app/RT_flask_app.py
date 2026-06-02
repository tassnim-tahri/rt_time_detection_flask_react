from flask import Flask, request
from flask_socketio import SocketIO, emit
from ultralytics import YOLO
import cv2
import base64
import numpy as np
import threading
import time
latest_frame = None
processed_frame = None
lock = threading.Lock()
running = True
app = Flask(__name__)
model = YOLO("model.pt")
LIVE_STATS = {
    "fps": 0,
    "detections": 0,
    "class_counts": {},
    "last_detection": None,
}

prev_time = time.time()
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading"
)
@socketio.on("frame")
def receive_frame(data):
    global latest_frame
    image_data = data["image"]
    header, encoded = image_data.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    with lock:
        latest_frame = frame
def detection_loop():
    global latest_frame, processed_frame, prev_time, LIVE_STATS
    while True:
        if latest_frame is None:
            continue
        with lock:
            frame = latest_frame.copy()
        results = model(frame, verbose=False)
        annotated = results[0].plot()
        _, buffer = cv2.imencode(".jpg", annotated)
        encoded = base64.b64encode(buffer).decode("utf-8")
        processed_frame = encoded
        last_detection = "None"
        if results[0].boxes is not None:
            for box in results[0].boxes:
                conf = float(box.conf[0])
                if conf > 0.5:
                    cls = int(box.cls[0])
                    name = model.names[cls]

                    LIVE_STATS["class_counts"][name] = (
                        LIVE_STATS["class_counts"].get(name, 0) + 1
                    )
                    last_detection = name
                    print(last_detection)
                    LIVE_STATS["detections"] += 1
        current_time = time.time()
        
        LIVE_STATS["last_detection"] = last_detection
        LIVE_STATS["fps"] = 1 / max(current_time - prev_time, 0.001)
        prev_time = current_time

        socketio.emit("response", {
            "frame": processed_frame,
            "stats": LIVE_STATS
        })
        time.sleep(0.03)  # ~30 FPS max
if __name__ == "__main__":
    thread = threading.Thread(target=detection_loop)
    thread.daemon = True
    thread.start()
    socketio.run(app, host="0.0.0.0", port=8000, debug=False)