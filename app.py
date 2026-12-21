# -*- coding: utf-8 -*-
"""
Система распознавания активности на уроке.
Backend: Flask + OpenCV + Ultralytics YOLO.
Запись: ручная и автоматическая по расписанию.
Снимки сохраняются в snapshots/ с интервалом 10–60 с.
"""

import csv
import json
import math
import os
import re
import threading
import time
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_file
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")
CSV_PATH = os.path.join(BASE_DIR, "detections.csv")
SCHEDULE_PATH = os.path.join(BASE_DIR, "schedule.json")

CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.4"))

INTERVAL_MIN = 10
INTERVAL_MAX = 60
INTERVAL_DEFAULT = 10

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

app = Flask(__name__)

print("[INFO] Загрузка модели:", MODEL_PATH)
model = YOLO(MODEL_PATH)


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.stats = []
        self.recording = False
        self.recording_source = None       # 'manual' | 'schedule' | None
        self.snapshot_interval = INTERVAL_DEFAULT   # секунд между снимками
        self.snapshots = 0
        self.csv_rows = 0
        self.last_snapshot_time = 0.0
        self.next_snapshot_at = 0.0        # для отображения обратного отсчёта


state = AppState()


# ---------------------------------------------------------------------------
# Расписание
# ---------------------------------------------------------------------------

TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def load_schedule():
    if not os.path.exists(SCHEDULE_PATH):
        return []
    try:
        with open(SCHEDULE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as exc:
        print("[WARN] Не удалось прочитать расписание:", exc)
        return []


def save_schedule(schedule):
    with open(SCHEDULE_PATH, "w", encoding="utf-8") as f:
        json.dump(schedule, f, ensure_ascii=False, indent=2)


def parse_hhmm(value):
    h, m = value.split(":")
    return int(h) * 60 + int(m)


def validate_entry(payload):
    days = payload.get("days")
    start = payload.get("start")
    end = payload.get("end")
    enabled = bool(payload.get("enabled", True))

    if not isinstance(days, list) or len(days) == 0:
        return None, "Выберите хотя бы один день недели"
    try:
        days = sorted({int(d) for d in days})
    except (TypeError, ValueError):
        return None, "Некорректные дни недели"
    if any(d < 0 or d > 6 for d in days):
        return None, "Некорректные дни недели"
    if not isinstance(start, str) or not TIME_RE.match(start):
        return None, "Некорректное время начала (формат ЧЧ:ММ)"
    if not isinstance(end, str) or not TIME_RE.match(end):
        return None, "Некорректное время конца (формат ЧЧ:ММ)"
    return {"days": days, "start": start, "end": end, "enabled": enabled}, None


def is_time_in_schedule(schedule, now=None):
    now = now or datetime.now()
    weekday = now.weekday()
    cur = now.hour * 60 + now.minute

    for entry in schedule:
        if not entry.get("enabled", True):
            continue
        days = entry.get("days") or []
        if not days:
            continue
        try:
            s = parse_hhmm(entry["start"])
            e = parse_hhmm(entry["end"])
        except Exception:
            continue

        if s == e:
            if weekday in days:
                return True
            continue

        if s < e:
            if weekday in days and s <= cur < e:
                return True
        else:
            if weekday in days and cur >= s:
                return True
            prev_day = (weekday - 1) % 7
            if prev_day in days and cur < e:
                return True
    return False


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def write_csv(ts, detections):
    rows = 0
    new_file = (not os.path.exists(CSV_PATH)) or os.path.getsize(CSV_PATH) == 0
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "class", "confidence", "x1", "y1", "x2", "y2"])
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        for name, conf, (x1, y1, x2, y2) in detections:
            writer.writerow([ts_str, name, f"{conf:.2f}", x1, y1, x2, y2])
            rows += 1
    if rows:
        with state.lock:
            state.csv_rows += rows


# ---------------------------------------------------------------------------
# Фоновые потоки
# ---------------------------------------------------------------------------

def camera_loop():
    cap = None
    while True:
        try:
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(CAMERA_INDEX)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            results = model.predict(frame, verbose=False, conf=CONF_THRESHOLD)[0]
            detections = []

            for box in results.boxes:
                cls_id = int(box.cls[0])
                name = model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append((name, conf, (x1, y1, x2, y2)))

                color = (0, 255, 65)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

            with state.lock:
                state.stats = [f"{name} — {conf:.0%}" for name, conf, _ in detections]

            # Снимок + запись CSV с интервалом state.snapshot_interval
            if state.recording:
                now_ts = time.time()
                with state.lock:
                    interval = state.snapshot_interval
                    last = state.last_snapshot_time

                if now_ts - last >= interval:
                    now = datetime.now()
                    snap_name = now.strftime("snap_%Y%m%d_%H%M%S_%f.jpg")
                    snap_path = os.path.join(SNAPSHOT_DIR, snap_name)
                    cv2.imwrite(snap_path, frame)

                    if detections:
                        write_csv(now, detections)

                    with state.lock:
                        state.snapshots += 1
                        state.last_snapshot_time = now_ts
                        state.next_snapshot_at = now_ts + state.snapshot_interval
                        print(f"[INFO] Снимок сохранён: {snap_name} "
                              f"(следующий через {state.snapshot_interval} с)")

            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                with state.lock:
                    state.frame = buf.tobytes()

        except Exception as exc:
            print("[ERROR] camera_loop:", exc)
            time.sleep(0.5)


def schedule_loop():
    """Запускает/останавливает запись по расписанию на переходах."""
    was_active = False
    while True:
        try:
            schedule = load_schedule()
            active = is_time_in_schedule(schedule)

            with state.lock:
                if active and not was_active:
                    if not state.recording:
                        state.recording = True
                        state.recording_source = "schedule"
                        state.last_snapshot_time = 0.0   # первый снимок — сразу
                        state.next_snapshot_at = time.time()
                        print("[INFO] Запись запущена по расписанию")
                elif not active and was_active:
                    if state.recording and state.recording_source == "schedule":
                        state.recording = False
                        state.recording_source = None
                        state.next_snapshot_at = 0.0
                        print("[INFO] Запись остановлена по расписанию")

            was_active = active

        except Exception as exc:
            print("[ERROR] schedule_loop:", exc)

        time.sleep(1.0)


# ---------------------------------------------------------------------------
# Видеопоток и страница
# ---------------------------------------------------------------------------

def gen_frames():
    while True:
        with state.lock:
            frame = state.frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.02)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats():
    with state.lock:
        return jsonify(list(state.stats))


# ---------------------------------------------------------------------------
# Запись
# ---------------------------------------------------------------------------

@app.get("/recording/status")
def recording_status():
    with state.lock:
        next_in = None
        if state.recording and state.next_snapshot_at:
            next_in = max(0, int(math.ceil(state.next_snapshot_at - time.time())))
        return jsonify({
            "active": state.recording,
            "source": state.recording_source,
            "snapshots": state.snapshots,
            "csv_rows": state.csv_rows,
            "csv_exists": os.path.exists(CSV_PATH),
            "interval": state.snapshot_interval,
            "next_in": next_in,
        })


@app.post("/recording/start")
def recording_start():
    with state.lock:
        if not state.recording:
            state.recording = True
            state.recording_source = "manual"
            state.last_snapshot_time = 0.0        # первый снимок сразу
            state.next_snapshot_at = time.time()
    return jsonify({"ok": True})


@app.post("/recording/stop")
def recording_stop():
    with state.lock:
        state.recording = False
        state.recording_source = None
        state.next_snapshot_at = 0.0
    return jsonify({"ok": True})


@app.post("/recording/interval")
def recording_interval():
    payload = request.get_json(silent=True) or {}
    try:
        seconds = int(payload.get("seconds", INTERVAL_DEFAULT))
    except (TypeError, ValueError):
        return jsonify({"error": "Некорректное значение"}), 400
    seconds = max(INTERVAL_MIN, min(INTERVAL_MAX, seconds))
    with state.lock:
        state.snapshot_interval = seconds
        # Пересчитываем ближайший снимок от последнего
        if state.recording and state.last_snapshot_time:
            state.next_snapshot_at = state.last_snapshot_time + seconds
    return jsonify({"seconds": seconds})


@app.get("/export/csv")
def export_csv():
    if not os.path.exists(CSV_PATH):
        return jsonify({"error": "CSV ещё не создан"}), 404
    return send_file(
        CSV_PATH,
        as_attachment=True,
        download_name="detections.csv",
        mimetype="text/csv",
    )


# ---------------------------------------------------------------------------
# API расписания
# ---------------------------------------------------------------------------

@app.get("/schedule")
def get_schedule():
    return jsonify(load_schedule())


@app.post("/schedule/add")
def add_schedule():
    payload = request.get_json(silent=True) or {}
    entry, err = validate_entry(payload)
    if err:
        return jsonify({"error": err}), 400

    schedule = load_schedule()
    entry["id"] = max([int(e.get("id", 0)) for e in schedule], default=0) + 1
    schedule.append(entry)
    save_schedule(schedule)
    return jsonify(schedule)


@app.post("/schedule/update/<int:entry_id>")
def update_schedule(entry_id):
    payload = request.get_json(silent=True) or {}
    entry, err = validate_entry(payload)
    if err:
        return jsonify({"error": err}), 400

    schedule = load_schedule()
    for item in schedule:
        if int(item.get("id", -1)) == entry_id:
            item.update(entry)
            save_schedule(schedule)
            return jsonify(schedule)
    return jsonify({"error": "Запись расписания не найдена"}), 404


@app.post("/schedule/delete/<int:entry_id>")
def delete_schedule(entry_id):
    schedule = load_schedule()
    new_schedule = [e for e in schedule if int(e.get("id", -1)) != entry_id]
    if len(new_schedule) == len(schedule):
        return jsonify({"error": "Запись расписания не найдена"}), 404
    save_schedule(new_schedule)
    return jsonify(new_schedule)


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------

def start_background_threads():
    threading.Thread(target=camera_loop, daemon=True, name="camera").start()
    threading.Thread(target=schedule_loop, daemon=True, name="schedule").start()


start_background_threads()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
