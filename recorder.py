import os
import csv
import time
import threading
from datetime import datetime

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception as e:  # noqa
    YOLO = None
    print(f'[recorder] ultralytics import failed: {e}')


class Recorder:
    def __init__(self, model_path='best.pt', output_dir='output', camera_source='0'):
        self.model_path = model_path
        self.output_dir = output_dir
        self.camera_source = camera_source
        os.makedirs(output_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._latest_frame = None
        self._stats = []
        self._active = False
        self._snapshots = 0
        self._csv_rows = 0
        self._csv_path = os.path.join(output_dir, 'activity.csv')

        self._camera_status = 'STARTING...'
        self._model_status = 'loading'
        self._model = None

        self._stop_event = threading.Event()
        self._last_log = 0.0

        threading.Thread(target=self._model_loop, daemon=True).start()
        threading.Thread(target=self._camera_loop, daemon=True).start()

    # ---------- публичные свойства ----------
    @property
    def active(self):
        with self._lock:
            return self._active

    @property
    def snapshots(self):
        with self._lock:
            return self._snapshots

    @property
    def csv_rows(self):
        with self._lock:
            return self._csv_rows

    @property
    def csv_exists(self):
        return os.path.exists(self._csv_path)

    @property
    def csv_path(self):
        return self._csv_path

    def get_stats(self):
        with self._lock:
            return list(self._stats)

    def get_debug(self):
        return {
            'status': self._camera_status,
            'camera_status': self._camera_status,
            'model_state': self._model_status,
            'model_status': self._model_status,
            'has_frame': self._latest_frame is not None,
            'active': self.active,
        }

    def start(self):
        with self._lock:
            self._active = True

    def stop(self):
        with self._lock:
            self._active = False

    def shutdown(self):
        self._stop_event.set()

    # ---------- кадр для /video_feed ----------
    def get_frame(self):
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return self._placeholder()
        return frame

    def _placeholder(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        text = self._camera_status
        if self._model_status == 'loading' and self._camera_status == 'ONLINE':
            text = 'ONLINE / LOADING MODEL...'
        elif self._model_status == 'error':
            text = f'MODEL ERROR / {self._camera_status}'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        x = max(10, (640 - tw) // 2)
        y = (480 + th) // 2
        cv2.putText(
            frame, text, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            (65, 255, 0), 2, cv2.LINE_AA,
        )
        return frame

    # ---------- модель ----------
    def _model_loop(self):
        if YOLO is None:
            self._model_status = 'error'
            print('[recorder] ultralytics not available')
            return
        try:
            self._model = YOLO(self.model_path)
            self._model_status = 'ready'
            print(f'[recorder] model loaded: {self.model_path}')
        except Exception as e:
            self._model_status = 'error'
            print(f'[recorder] model load failed: {e}')

    # ---------- камера ----------
    def _open_capture(self):
        source = self.camera_source
        if str(source).isdigit():
            source = int(source)
        return cv2.VideoCapture(source)

    def _camera_loop(self):
        cap = None
        while not self._stop_event.is_set():
            if cap is None or not cap.isOpened():
                self._camera_status = 'CONNECTING CAMERA...'
                try:
                    cap = self._open_capture()
                except Exception as e:
                    print(f'[recorder] open camera error: {e}')
                    self._camera_status = 'NO SIGNAL'
                    time.sleep(2)
                    continue

                if not cap.isOpened():
                    self._camera_status = 'NO SIGNAL'
                    print(f'[recorder] cannot open camera: {self.camera_source}')
                    cap.release()
                    cap = None
                    time.sleep(2)
                    continue

                self._camera_status = 'ONLINE'
                print(f'[recorder] camera online: {self.camera_source}')

            ok, frame = cap.read()
            if not ok:
                print('[recorder] frame read failed, reconnecting')
                cap.release()
                cap = None
                self._camera_status = 'RECONNECTING...'
                time.sleep(1)
                continue

            self._process_frame(frame)
            time.sleep(0.02)

    def _process_frame(self, frame):
        annotated = frame
        labels = []

        model = self._model
        if model is not None:
            try:
                results = model.predict(frame, verbose=False)
                if results:
                    boxes = results[0].boxes
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = model.names.get(cls_id, str(cls_id))
                        labels.append(f'{label} ({conf:.2f})')
                    annotated = results[0].plot()
            except Exception as e:
                print(f'[recorder] predict error: {e}')

        with self._lock:
            self._latest_frame = annotated
            self._stats = labels

        if self._active and labels:
            now = time.time()
            if now - self._last_log >= 0.5:
                self._last_log = now
                self._log_detection(annotated, labels)

    def _log_detection(self, annotated, labels):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        try:
            cv2.imwrite(os.path.join(self.output_dir, f'snap_{ts}.jpg'), annotated)
            with self._lock:
                self._snapshots += 1
        except Exception as e:
            print(f'[recorder] snapshot error: {e}')

        try:
            write_header = not os.path.exists(self._csv_path)
            with open(self._csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(['timestamp', 'activity'])
                for label in labels:
                    writer.writerow([datetime.now().isoformat(), label])
                    with self._lock:
                        self._csv_rows += 1
        except Exception as e:
            print(f'[recorder] csv error: {e}')
