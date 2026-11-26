import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "face_data"
FACES_DIR = DATA_DIR / "faces"
MODEL_PATH = DATA_DIR / "faces.yml"
LABELS_PATH = DATA_DIR / "labels.json"
FACE_SIZE = (200, 200)


def create_recognizer():
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV's face module is missing. Install opencv-contrib-python."
        )
    return cv2.face.LBPHFaceRecognizer_create()


def load_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError("Could not load OpenCV's face detection model.")
    return detector


def load_labels():
    if not LABELS_PATH.exists():
        return {}
    try:
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read {LABELS_PATH}: {error}") from error
    if not isinstance(labels, dict):
        raise RuntimeError(f"Invalid labels file: {LABELS_PATH}")
    return {int(label_id): str(name) for label_id, name in labels.items()}


def save_labels(labels):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    serialized = {str(label_id): name for label_id, name in labels.items()}
    LABELS_PATH.write_text(
        json.dumps(serialized, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def normalize_face(face):
    resized = cv2.resize(face, FACE_SIZE)
    return cv2.equalizeHist(resized)


def train_model(labels):
    images = []
    image_labels = []
    for label_id in labels:
        label_dir = FACES_DIR / str(label_id)
        for image_path in sorted(label_dir.glob("*.png")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise RuntimeError(f"Could not read saved face image: {image_path}")
            images.append(normalize_face(image))
            image_labels.append(label_id)

    if not images:
        raise RuntimeError("No enrolled face images were found.")

    recognizer = create_recognizer()
    recognizer.train(images, np.asarray(image_labels, dtype=np.int32))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(MODEL_PATH))


def open_camera(camera_index):
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open camera {camera_index}. Check that it is connected "
            "and not in use by another application."
        )
    return camera


class FaceRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Local Face Recognition")
        self.setMinimumSize(850, 570)

        self.camera = None
        self.mode = None
        self.detector = None
        self.recognizer = None
        self.last_gray = None
        self.last_faces = ()
        self.enrollment_name = ""
        self.enrollment_label_id = None
        self.sample_target = 0
        self.samples_saved = 0
        self.threshold = 70.0
        self.labels = {}

        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._update_frame)
        self._build_ui()
        self.refresh_people()

    def _build_ui(self):
        central = QWidget()
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(18, 18, 18, 12)

        title = QLabel("Local Face Recognition")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        main_layout.addWidget(title)
        subtitle = QLabel(
            "Enroll only people who have agreed to participate. Face matching can be inaccurate."
        )
        main_layout.addWidget(subtitle)

        content = QHBoxLayout()
        controls = QWidget()
        controls.setFixedWidth(260)
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 12, 14, 0)

        enrollment = QGroupBox("Enroll a person")
        enrollment_layout = QVBoxLayout(enrollment)
        enrollment_layout.addWidget(QLabel("Name"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter a name")
        enrollment_layout.addWidget(self.name_input)
        enrollment_layout.addWidget(QLabel("Samples to capture"))
        self.sample_count_input = QSpinBox()
        self.sample_count_input.setRange(1, 100)
        self.sample_count_input.setValue(20)
        enrollment_layout.addWidget(self.sample_count_input)
        self.enroll_button = QPushButton("Start enrollment")
        self.enroll_button.clicked.connect(self.start_enrollment)
        enrollment_layout.addWidget(self.enroll_button)
        self.capture_button = QPushButton("Capture face sample")
        self.capture_button.setEnabled(False)
        self.capture_button.clicked.connect(self.capture_sample)
        enrollment_layout.addWidget(self.capture_button)
        controls_layout.addWidget(enrollment)

        recognition = QGroupBox("Recognition")
        recognition_layout = QVBoxLayout(recognition)
        recognition_layout.addWidget(QLabel("Unknown-face threshold"))
        self.threshold_input = QDoubleSpinBox()
        self.threshold_input.setRange(1, 200)
        self.threshold_input.setValue(70)
        recognition_layout.addWidget(self.threshold_input)
        self.recognize_button = QPushButton("Start recognition")
        self.recognize_button.clicked.connect(self.start_recognition)
        recognition_layout.addWidget(self.recognize_button)
        self.stop_button = QPushButton("Stop camera")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_camera)
        recognition_layout.addWidget(self.stop_button)
        controls_layout.addWidget(recognition)

        people_group = QGroupBox("Enrolled people")
        people_layout = QVBoxLayout(people_group)
        self.people_list = QListWidget()
        people_layout.addWidget(self.people_list)
        refresh_button = QPushButton("Refresh list")
        refresh_button.clicked.connect(self.refresh_people)
        people_layout.addWidget(refresh_button)
        controls_layout.addWidget(people_group)
        controls_layout.addStretch(1)
        content.addWidget(controls)

        self.preview = QLabel("Camera preview will appear here")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(480, 360)
        self.preview.setStyleSheet(
            "background-color: #202124; color: white; font-size: 14px;"
        )
        content.addWidget(self.preview, 1)
        main_layout.addLayout(content, 1)

        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready. Choose an action to begin.")

    def _show_error(self, error):
        QMessageBox.critical(self, "Face recognition error", str(error))
        self.statusBar().showMessage(f"Error: {error}")

    def _prepare_camera(self, mode):
        self.detector = load_detector()
        self.camera = open_camera(0)
        self.mode = mode
        self.last_gray = None
        self.last_faces = ()
        self.enroll_button.setEnabled(False)
        self.recognize_button.setEnabled(False)
        self.capture_button.setEnabled(mode == "enroll")
        self.stop_button.setEnabled(True)
        self.timer.start()

    def start_enrollment(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(
                self, "Name required", "Enter a name before starting enrollment."
            )
            return
        try:
            labels = load_labels()
            label_id = next(
                (
                    current_id
                    for current_id, known_name in labels.items()
                    if known_name.casefold() == name.casefold()
                ),
                None,
            )
            if label_id is None:
                label_id = max(labels, default=-1) + 1
            self.enrollment_name = name
            self.enrollment_label_id = label_id
            self.sample_target = self.sample_count_input.value()
            self.samples_saved = 0
            (FACES_DIR / str(label_id)).mkdir(parents=True, exist_ok=True)
            self._prepare_camera("enroll")
            self.statusBar().showMessage(
                f"Enrollment started for {name}. Show one face, then capture a sample."
            )
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self._release_camera()
            self._show_error(error)

    def start_recognition(self):
        try:
            threshold = self.threshold_input.value()
            if threshold <= 0:
                raise ValueError("Threshold must be greater than zero.")
            if not MODEL_PATH.exists():
                raise RuntimeError("No trained model found. Enroll a person first.")
            labels = load_labels()
            if not labels:
                raise RuntimeError("No enrolled people found. Enroll a person first.")
            self.recognizer = create_recognizer()
            self.recognizer.read(str(MODEL_PATH))
            self.threshold = threshold
            self.labels = labels
            self._prepare_camera("recognize")
            self.statusBar().showMessage(
                "Recognition started. Click Stop camera to finish."
            )
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self._release_camera()
            self._show_error(error)

    def capture_sample(self):
        if self.mode != "enroll" or self.last_gray is None:
            return
        if len(self.last_faces) != 1:
            self.statusBar().showMessage(
                "Show exactly one detected face before capturing."
            )
            return
        x, y, width, height = self.last_faces[0]
        try:
            face = normalize_face(self.last_gray[y : y + height, x : x + width])
            image_path = (
                FACES_DIR
                / str(self.enrollment_label_id)
                / f"{time.time_ns()}.png"
            )
            if not cv2.imwrite(str(image_path), face):
                raise RuntimeError(f"Could not save face image: {image_path}")
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self._show_error(error)
            return

        self.samples_saved += 1
        self.statusBar().showMessage(
            f"Captured {self.samples_saved}/{self.sample_target} samples for "
            f"{self.enrollment_name}."
        )
        if self.samples_saved >= self.sample_target:
            self.stop_camera()

    def _update_frame(self):
        if self.camera is None:
            return
        try:
            ok, frame = self.camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the camera.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )
            self.last_gray = gray
            self.last_faces = faces

            for x, y, width, height in faces:
                name = None
                if self.mode == "recognize":
                    face = normalize_face(gray[y : y + height, x : x + width])
                    label_id, distance = self.recognizer.predict(face)
                    name = self.labels.get(label_id, "Unknown")
                    if distance > self.threshold:
                        name = "Unknown"
                    name = f"{name} ({distance:.0f})"
                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), (0, 255, 0), 2
                )
                if name:
                    cv2.putText(
                        frame,
                        name,
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

            if self.mode == "enroll":
                instruction = (
                    f"Samples: {self.samples_saved}/{self.sample_target} "
                    "| Click Capture face sample"
                )
                cv2.putText(
                    frame,
                    instruction,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, channels = rgb_frame.shape
            image = QImage(
                rgb_frame.data,
                width,
                height,
                channels * width,
                QImage.Format.Format_RGB888,
            ).copy()
            pixmap = QPixmap.fromImage(image).scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview.setPixmap(pixmap)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            self.stop_camera()
            self._show_error(error)

    def _finish_enrollment(self):
        if self.samples_saved == 0:
            self.statusBar().showMessage("No samples saved; enrollment was not changed.")
            return
        labels = load_labels()
        labels[self.enrollment_label_id] = self.enrollment_name
        save_labels(labels)
        train_model(labels)
        self.refresh_people()
        self.statusBar().showMessage(
            f"Enrolled {self.enrollment_name} with {self.samples_saved} new sample(s)."
        )

    def stop_camera(self):
        stopped_mode = self.mode
        error = None
        if stopped_mode == "enroll":
            try:
                self._finish_enrollment()
            except (OSError, RuntimeError, ValueError, cv2.error) as caught_error:
                error = caught_error
        self._release_camera()
        if error is not None:
            self._show_error(error)
        elif stopped_mode == "recognize":
            self.statusBar().showMessage("Recognition stopped.")
        elif stopped_mode == "enroll" and self.samples_saved == 0:
            self.statusBar().showMessage("Enrollment stopped; no samples were saved.")

    def _release_camera(self):
        self.timer.stop()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.mode = None
        self.detector = None
        self.recognizer = None
        self.last_gray = None
        self.last_faces = ()
        self.preview.clear()
        self.preview.setText("Camera preview will appear here")
        self.capture_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.enroll_button.setEnabled(True)
        self.recognize_button.setEnabled(True)

    def refresh_people(self):
        try:
            labels = load_labels()
            self.people_list.clear()
            for label_id in sorted(labels):
                self.people_list.addItem(labels[label_id])
        except (OSError, RuntimeError, ValueError) as error:
            self._show_error(error)

    def closeEvent(self, event):
        self.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = FaceRecognitionApp()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
