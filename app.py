import cv2
import threading
import time
import os
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO  # your model

# Flask setup
app = Flask(__name__)

# Global variables
video_stream = None
output_frame = None
lock = threading.Lock()

# Default video path used when starting analysis (change as needed)
DEFAULT_VIDEO_PATH = "C:/Users/User/Downloads/camera11.mp4"

# Load YOLOv9s model
try:
    model = YOLO("yolov9s.pt")
    print("✅ YOLOv9s model loaded successfully.")
except Exception as e:
    print(f"❌ Failed to load YOLOv9s: {e}")
    model = None

# Vehicle classes
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]

analytics_data = {
    "total_vehicles_detected": 0,
    "moving_vehicles": 0,
    "stationary_vehicles": 0,
    "vehicle_types": {},
    "fence_breaches": 0,
    "average_speed": 0.0,
    "frames_processed": 0,
    "fps": 0.0
}

# Virtual fence
VIRTUAL_FENCE_ZONE = [
    (100, 100), (2000, 100), (2000, 1380), (100, 1380)
]


class VideoCamera:
    def __init__(self, source=0):
        # Use provided source (could be file path or integer for webcam)
        self.video = cv2.VideoCapture(source)
        if not self.video.isOpened():
            print(f"⚠️ Could not open video source: {source}. Trying webcam (0)...")
            self.video = cv2.VideoCapture(0)
            if not self.video.isOpened():
                print("❌ No video source available.")
                # do not exit; set running False so start fails gracefully
                self.running = False
                return

        self.running = True
        self.thread = threading.Thread(target=self.update)
        self.thread.daemon = True
        self.thread.start()

        self.start_time = time.time()
        self.frame_count = 0
        self.tracked_vehicles = {}
        self.next_vehicle_id = 0
        self.stationary_threshold = 10
        self.stationary_time_threshold = 2

    def __del__(self):
        self.running = False
        if hasattr(self, "video") and self.video.isOpened():
            self.video.release()

    def update(self):
        global output_frame, analytics_data, lock
        while getattr(self, "running", False):
            ret, frame = self.video.read()
            if not ret:
                # if end of file, stop gracefully
                print("🔁 No frame (end or read error). Sleeping briefly...")
                time.sleep(0.1)
                continue

            processed_frame, current_frame_stats = self.perform_analytics(frame.copy())

            with lock:
                analytics_data["total_vehicles_detected"] = len(self.tracked_vehicles)
                analytics_data["moving_vehicles"] = sum(1 for v in self.tracked_vehicles.values() if v["status"] == "moving")
                analytics_data["stationary_vehicles"] = sum(1 for v in self.tracked_vehicles.values() if v["status"] == "stationary" and (time.time() - v["last_seen"]) >= self.stationary_time_threshold)
                analytics_data["vehicle_types"] = {}
                for v in self.tracked_vehicles.values():
                    t = v["type"]
                    analytics_data["vehicle_types"][t] = analytics_data["vehicle_types"].get(t, 0) + 1
                analytics_data["fence_breaches"] += current_frame_stats["fence_breaches_this_frame"]
                analytics_data["frames_processed"] += current_frame_stats["frames_processed"]

                self.frame_count += 1
                elapsed = time.time() - self.start_time
                if elapsed > 1:
                    analytics_data["fps"] = self.frame_count / elapsed
                    self.frame_count = 0
                    self.start_time = time.time()

                output_frame = processed_frame.copy()

    def perform_analytics(self, frame):
        h, w, _ = frame.shape
        effective_fence_zone = [(min(max(0, x), w - 1), min(max(0, y), h - 1)) for x, y in VIRTUAL_FENCE_ZONE]
        current_time = time.time()
        current_frame_stats = {
            "fence_breaches_this_frame": 0,
            "frames_processed": 1
        }

        # Draw fence
        pts = np.array(effective_fence_zone, np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], True, (0, 255, 255), 2)
        cv2.putText(frame, "Virtual Fence Zone", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # YOLO detection
        detected_objects_in_frame = {}
        if model:
            try:
                results = model(frame)[0]
                for box in results.boxes:
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    obj_type = model.names.get(cls_id, str(cls_id))
                    if obj_type in VEHICLE_CLASSES and conf > 0.3:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        detected_objects_in_frame[(cx, cy)] = {
                            "bbox": (x1, y1, x2 - x1, y2 - y1),
                            "type": obj_type,
                            "confidence": conf
                        }
            except Exception as e:
                print("Model inference error:", e)

        matched = set()
        for vid, tracked in list(self.tracked_vehicles.items()):
            last_x, last_y = tracked["last_pos"]
            best_dist = float("inf")
            best_pos = None

            for pos in detected_objects_in_frame:
                dist = ((pos[0] - last_x) ** 2 + (pos[1] - last_y) ** 2) ** 0.5
                if dist < best_dist and dist < 70:
                    best_dist = dist
                    best_pos = pos

            if best_pos:
                det = detected_objects_in_frame[best_pos]
                tracked["last_pos"] = best_pos
                tracked["last_seen"] = current_time
                tracked["history"].append((*best_pos, current_time))
                if len(tracked["history"]) > 30:
                    tracked["history"].pop(0)

                duration = current_time - tracked["history"][0][2]
                dist = ((tracked["history"][-1][0] - tracked["history"][0][0]) ** 2 +
                        (tracked["history"][-1][1] - tracked["history"][0][1]) ** 2) ** 0.5
                tracked["status"] = "stationary" if duration >= self.stationary_time_threshold and dist < self.stationary_threshold else "moving"

                inside_fence = cv2.pointPolygonTest(np.array(effective_fence_zone, np.int32), best_pos, False) > 0
                if inside_fence and not tracked.get("in_fence_prev_frame", False):
                    current_frame_stats["fence_breaches_this_frame"] += 1
                tracked["in_fence_prev_frame"] = inside_fence

                x, y, bw, bh = det["bbox"]
                color = (0, 255, 0) if tracked["status"] == "moving" else (0, 0, 255)
                label = f"{tracked['type']} ID: {vid} ({tracked['status']})"
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                matched.add(best_pos)

        for pos, det in detected_objects_in_frame.items():
            if pos not in matched:
                new_id = self.next_vehicle_id
                self.next_vehicle_id += 1
                inside_fence = cv2.pointPolygonTest(np.array(effective_fence_zone, np.int32), pos, False) > 0
                self.tracked_vehicles[new_id] = {
                    "last_pos": pos,
                    "status": "moving",
                    "last_seen": current_time,
                    "type": det["type"],
                    "history": [(pos[0], pos[1], current_time)],
                    "in_fence_prev_frame": inside_fence
                }
                x, y, bw, bh = det["bbox"]
                label = f"{det['type']} ID: {new_id} (moving)"
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Remove lost vehicles
        for vid in list(self.tracked_vehicles.keys()):
            if current_time - self.tracked_vehicles[vid]["last_seen"] > 5:
                del self.tracked_vehicles[vid]

        # Overlay stats (non-dict values)
        y_offset = 30
        for i, (k, v) in enumerate(analytics_data.items()):
            if isinstance(v, dict):
                continue
            cv2.putText(frame, f"{k.replace('_', ' ').title()}: {v}", (10, y_offset + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame, current_frame_stats

    def get_frame(self):
        global output_frame, lock
        with lock:
            if output_frame is None:
                return None
            ret, jpeg = cv2.imencode('.jpg', output_frame)
            return jpeg.tobytes()


def generate_frames():
    while True:
        if video_stream and getattr(video_stream, "running", False):
            frame = video_stream.get_frame()
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                time.sleep(0.05)
        else:
            time.sleep(0.1)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/analytics_data')
def get_analytics_data():
    global analytics_data, lock
    with lock:
        return jsonify(analytics_data)


@app.route('/start_video', methods=['POST'])
def start_video():
    global video_stream, analytics_data
    if video_stream is None:
        # reset analytics
        analytics_data.update({k: 0 if isinstance(v, (int, float)) else {} for k, v in analytics_data.items()})
        # choose file if exists, otherwise webcam
        source = DEFAULT_VIDEO_PATH if os.path.exists(DEFAULT_VIDEO_PATH) else 0
        video_stream = VideoCamera(source)
        # If video_stream failed to start, video_stream.running may be False
        if not getattr(video_stream, "running", True):
            video_stream = None
            return jsonify({"status": "Failed to open video source."}), 500
        return jsonify({"status": f"Video stream started using {'file' if source != 0 else 'webcam'}."})
    return jsonify({"status": "Already running"}), 400


@app.route('/stop_video', methods=['POST'])
def stop_video():
    global video_stream
    if video_stream:
        video_stream.running = False
        # wait for thread to finish
        try:
            video_stream.thread.join(timeout=2.0)
        except Exception:
            pass
        video_stream = None
        return jsonify({"status": "Stopped."})
    return jsonify({"status": "No stream running."}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
