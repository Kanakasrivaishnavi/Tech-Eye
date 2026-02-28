from flask import Flask, Response, render_template, request, jsonify
import cv2
import numpy as np
import json
from ultralytics import YOLO

app = Flask(__name__)

MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.5

# Load YOLO model
model = YOLO(MODEL_PATH)

# Initialize camera state
cams = {
    0: {
        "cap": cv2.VideoCapture(0),
        "polygon": [],
        "alert": True
    },
    1: {
        "cap": cv2.VideoCapture(1),
        "polygon": [],
        "alert": True
    }
}

@app.route('/')
def index():
    cameras = [{"idx": idx} for idx in cams.keys()]
    return render_template("index.html", cameras=cameras)

def generate_frames(cam_idx):
    cap = cams[cam_idx]["cap"]
    while True:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Draw polygon zone
        if cams[cam_idx]["polygon"]:
            pts = np.array(cams[cam_idx]["polygon"], np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

        # YOLO detection
        results = model.predict(source=frame, classes=[0], conf=CONFIDENCE_THRESHOLD, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Check if inside zone
                if cams[cam_idx]["polygon"] and cams[cam_idx]["alert"]:
                    inside = cv2.pointPolygonTest(np.array(cams[cam_idx]["polygon"], np.int32), (cx, cy), False)
                    if inside >= 0:
                        cv2.putText(frame, "ALERT! Person Inside Zone", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
                        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        ret, buffer = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed/<int:cam_idx>')
def video_feed(cam_idx):
    return Response(generate_frames(cam_idx),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/load_zone/<int:cam_idx>')
def load_zone(cam_idx):
    return jsonify({"polygon": cams[cam_idx]["polygon"]})

@app.route('/save_zone', methods=['POST'])
def save_zone():
    data = request.get_json()
    cam = data['cam']
    cams[cam]["polygon"] = data['polygon']
    return jsonify({"ok": True})

@app.route('/clear_zone', methods=['POST'])
def clear_zone():
    data = request.get_json()
    cam = data['cam']
    cams[cam]["polygon"] = []
    return jsonify({"ok": True})

@app.route('/toggle_alert', methods=['POST'])
def toggle_alert():
    data = request.get_json()
    cam = data['cam']
    cams[cam]["alert"] = not cams[cam]["alert"]
    return jsonify({"ok": True, "enabled": cams[cam]["alert"]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
