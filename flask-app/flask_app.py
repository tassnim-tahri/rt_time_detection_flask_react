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
    "active_tracks": 0,
    "track_ids": [],
    "frame_index": 0,
    "total_detections": 0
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
    try:
        image_data = data.get("image")
        
        if not image_data or not isinstance(image_data, str):
            print("Invalid image data received")
            return
        
        # Handle data URL format: "data:image/jpeg;base64,..."
        if "," in image_data:
            header, encoded = image_data.split(",", 1)
        else:
            encoded = image_data
        
        # Decode base64
        img_bytes = base64.b64decode(encoded)
        
        if not img_bytes:
            print("Empty base64 data")
            return
        
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None:
            print("Failed to decode image")
            return
        
        with lock:
            latest_frame = frame
            
    except Exception as e:
        print(f"Error receiving frame: {e}")

def detection_loop():
    global latest_frame, processed_frame, prev_time, LIVE_STATS
    frame_count = 0
    
    while True:
        if latest_frame is None:
            continue
        
        try:
            with lock:
                frame = latest_frame.copy()
            
            frame_count += 1
            
            # Run YOLO detection with tracking enabled
            results = model.track(frame, verbose=False, persist=True)
            
            # Plot results
            annotated = results[0].plot()
            
            # Extract tracking and detection info
            detection_list = []
            active_track_ids = []
            
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    conf = float(box.conf[0])
                    if conf > 0.5:
                        cls = int(box.cls[0])
                        name = model.names[cls]
                        
                        # Get track ID if available
                        track_id = None
                        if box.id is not None:
                            track_id = int(box.id[0])
                            active_track_ids.append(track_id)
                        
                        # Get bbox in xyxy format
                        xyxy = box.xyxy[0].cpu().numpy().tolist() if hasattr(box.xyxy[0], 'cpu') else box.xyxy[0].tolist()
                        
                        detection_list.append({
                            "class": name,
                            "confidence": conf,
                            "bbox": xyxy,
                            "track_id": track_id
                        })
            
            # Encode processed frame
            _, buffer = cv2.imencode(".jpg", annotated)
            encoded = base64.b64encode(buffer).decode("utf-8")
            processed_frame = encoded
            
            # Update stats
            last_detection = "None"
            LIVE_STATS["frame_index"] = frame_count
            LIVE_STATS["active_tracks"] = len(set(active_track_ids)) if active_track_ids else 0
            LIVE_STATS["track_ids"] = list(set(active_track_ids))
            LIVE_STATS["detections"] = len(detection_list)
            LIVE_STATS["total_detections"] += len(detection_list)
            
            # Count classes
            for det in detection_list:
                class_name = det["class"]
                LIVE_STATS["class_counts"][class_name] = LIVE_STATS["class_counts"].get(class_name, 0) + 1
                last_detection = class_name
            
            LIVE_STATS["last_detection"] = last_detection
            
            # Calculate FPS
            current_time = time.time()
            LIVE_STATS["fps"] = 1 / max(current_time - prev_time, 0.001)
            prev_time = current_time
            
            socketio.emit("response", {
                "frame": processed_frame,
                "stats": LIVE_STATS
            })
            
            time.sleep(0.03)  # ~30 FPS max
            
        except Exception as e:
            print(f"Error in detection loop: {e}")
            continue

if __name__ == "__main__":
    thread = threading.Thread(target=detection_loop)
    thread.daemon = True
    thread.start()
    socketio.run(app, host="0.0.0.0", port=8000, debug=False)