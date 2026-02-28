import sys
import os
import cv2
import json
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel,
    QMessageBox, QHBoxLayout, QTabWidget
)
from PyQt5.QtCore import QTimer, Qt, QUrl
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtMultimedia import QSoundEffect  # Import for sound

from ultralytics import YOLO

# ✅ Handle PyTorch safe loading for Ultralytics model
import torch
from torch.serialization import add_safe_globals
from ultralytics.nn.tasks import DetectionModel
add_safe_globals([DetectionModel])  # trust YOLO model class

# -------------------- Configuration --------------------
MODEL_PATH = "yolov8n.pt"  # YOLOv8 Nano
CONFIDENCE_THRESHOLD = 0.5
ALERT_SOUND_PATH = "alert.wav"  # Provide your alert sound file here


# -------------------- Video Widget --------------------
class VideoWidget(QLabel):
    def __init__(self, cam_index=0, save_file="zone.json", parent=None):
        super().__init__(parent)
        self.cam_index = cam_index
        self.save_file = save_file

        self.cap = cv2.VideoCapture(cam_index)
        self.model = YOLO(MODEL_PATH)

        self.polygon_points = []
        self.alert_enabled = True

        self.load_zone()

        # Sound setup
        self.sound = QSoundEffect()
        self.sound.setSource(QUrl.fromLocalFile(ALERT_SOUND_PATH))
        self.sound.setLoopCount(QSoundEffect.Infinite)
        self.sound.setVolume(0.5)

        self.is_alert_playing = False

        # Start video update timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def load_zone(self):
        if os.path.exists(self.save_file):
            with open(self.save_file, "r") as f:
                self.polygon_points = json.load(f)

    def save_zone(self):
        if len(self.polygon_points) > 2:
            with open(self.save_file, "w") as f:
                json.dump(self.polygon_points, f)
            QMessageBox.information(self, "Zone Saved", f"Zone saved for Camera {self.cam_index}")

    def clear_zone(self):
        self.polygon_points = []
        if os.path.exists(self.save_file):
            os.remove(self.save_file)
        QMessageBox.information(self, "Zone Cleared", f"Zone cleared for Camera {self.cam_index}")

    def toggle_alert(self):
        self.alert_enabled = not self.alert_enabled
        if not self.alert_enabled:
            self.stop_alert_sound()
        state = "enabled" if self.alert_enabled else "disabled"
        QMessageBox.information(self, "Alert", f"Alerts {state} for Camera {self.cam_index}")

    def stop_alert_sound(self):
        if self.is_alert_playing:
            self.sound.stop()
            self.is_alert_playing = False

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.polygon_points.append((event.x(), event.y()))

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.polygon_points:
            pts = np.array(self.polygon_points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color=(255, 0, 0))
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        alert_triggered = False

        results = self.model.predict(source=frame, classes=[0], conf=CONFIDENCE_THRESHOLD, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)
                cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                if self.polygon_points and self.alert_enabled:
                    inside = cv2.pointPolygonTest(np.array(self.polygon_points, np.int32), (cx, cy), False)
                    if inside >= 0:
                        alert_triggered = True
                        cv2.putText(frame, "ALERT! Person Inside Restricted Zone",
                                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
                        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # Play or stop alert sound based on detection
        if alert_triggered and not self.is_alert_playing:
            self.sound.play()
            self.is_alert_playing = True
        elif not alert_triggered and self.is_alert_playing:
            self.stop_alert_sound()

        h, w, ch = frame.shape
        img = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(img))


# -------------------- Camera Tab --------------------
class CameraTab(QWidget):
    def __init__(self, cam_index=0, save_file="zone.json"):
        super().__init__()

        self.video_widget = VideoWidget(cam_index, save_file)

        # Buttons
        save_btn = QPushButton("Save Zone")
        save_btn.clicked.connect(self.video_widget.save_zone)

        clear_btn = QPushButton("Clear Zone")
        clear_btn.clicked.connect(self.video_widget.clear_zone)

        alert_btn = QPushButton("Toggle Alerts")
        alert_btn.clicked.connect(self.video_widget.toggle_alert)

        stop_alert_btn = QPushButton("Stop Alert Sound")
        stop_alert_btn.clicked.connect(self.video_widget.stop_alert_sound)

        # Layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(save_btn)
        button_layout.addWidget(clear_btn)
        button_layout.addWidget(alert_btn)
        button_layout.addWidget(stop_alert_btn)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.video_widget)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)


# -------------------- Main Window --------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Restricted Zone Monitor - Multi-Camera")
        self.setGeometry(100, 100, 1200, 800)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tabs.addTab(CameraTab(0, "zone_cam0.json"), "Camera 0")
        self.tabs.addTab(CameraTab(1, "zone_cam1.json"), "Camera 1")


# -------------------- Application Entry --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
