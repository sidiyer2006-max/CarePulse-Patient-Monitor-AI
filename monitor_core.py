"""
CarePulse AI - Patient Activity & Posture Monitoring Engine
YOLOv8-Pose (17 keypoints) + YOLOv8 object detection + frame-difference motion tracking.

NOTE: Demonstration software. Heart rate / SpO2 / respiration values are SIMULATED from
the activity state and are NOT real measurements. This is not a certified medical device.
"""

import csv
import json
import logging
import os
import platform
import shutil
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    try:  # keep the app fully offline: no analytics / sync calls
        from ultralytics import settings as _yolo_settings
        _yolo_settings.update({"sync": False})
    except Exception:
        pass
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "\n[ERROR] The 'ultralytics' package is not installed.\n"
        "        Run:  pip install -r requirements.txt\n"
        "        (or simply use start_website.bat / start_website.sh which do it for you)\n"
    ) from exc


class _DropUltralyticsDeprecation(logging.Filter):
    """Ultralytics logs a 'half is deprecated' line on every GPU inference; drop that spam."""

    def filter(self, record):
        return "is deprecated and will be removed in the future" not in record.getMessage()


logging.getLogger("ultralytics").addFilter(_DropUltralyticsDeprecation())


ACTIVITY_COLUMNS = [
    "event_type", "patient_id", "camera_id", "ward_id",
    "start_sec", "end_sec", "duration_sec", "confidence", "timestamp",
]
FRAME_COLUMNS = [
    "timestamp_sec", "patient_id", "camera_id", "posture", "torso_angle",
    "heart_rate", "rest_phase", "sleep_phase_true", "staff_present",
    "meal_activity", "motion_score", "no_motion_duration_sec", "alarm_triggered",
]
DEMO_CYCLE_SEC = 45.0

# Leave a CPU core free for the web server so the dashboard never starves while the AI runs.
try:
    import torch
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) - 1)))
except Exception:
    pass

def pick_device():
    """Returns (device, use_half, label). Uses an NVIDIA GPU (CUDA) or Apple GPU (MPS) when available."""
    try:
        import torch
        if torch.cuda.is_available():
            return 0, True, torch.cuda.get_device_name(0)
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps", False, "Apple GPU"
    except Exception:
        pass
    return "cpu", False, "CPU"


class Debouncer:
    """Turns a flickery boolean signal into a stable one (separate on/off delays)."""

    def __init__(self, on_delay=0.0, off_delay=0.0):
        self.on_delay = on_delay
        self.off_delay = off_delay
        self.state = False
        self._pending = None
        self._since = 0.0

    def update(self, raw, now):
        raw = bool(raw)
        if raw == self.state:
            self._pending = None
            return self.state
        if self._pending != raw:
            self._pending = raw
            self._since = now
        delay = self.on_delay if raw else self.off_delay
        if now - self._since >= delay:
            self.state = raw
            self._pending = None
        return self.state


class PatientMonitorEngine:
    def __init__(self, base_dir=None):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.output_dir = self.base_dir / "output"
        self.snapshots_dir = self.output_dir / "snapshots"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.activity_csv = self.output_dir / "activity_log.csv"
        self.frame_csv = self.output_dir / "frame_log.csv"
        self.summary_json = self.output_dir / "summary.json"

        self._set_device(*pick_device())
        pose_file = self._find_model("yolov8n-pose.pt")
        obj_file = self._find_model("yolov8n.pt")
        print(f"[INFO] Loading YOLOv8-Pose model: {pose_file}")
        self.pose_model = YOLO(str(pose_file))
        print(f"[INFO] Loading YOLOv8 object model: {obj_file}")
        self.obj_model = YOLO(str(obj_file))
        self._warm_up()

        # ---- Configurable settings -------------------------------------------------
        self.patient_id = "P001"
        self.patient_name = "Eleanor Vance"
        self.patient_age = 68
        self.condition = "Post-Op Cardiac Observation"
        self.camera_id = "CAM01"
        self.ward_id = "WARD-A"
        self.room_id = "Room 304 - Bed 2"
        self.camera_angle = "desk"  # 'desk' (eye-level webcam) or 'overhead'
        self.no_motion_alert_seconds = 10.0
        self.motion_threshold = 2.0
        self.frame_width = 640
        self.frame_height = 480
        self.show_skeleton = True

        # ---- Source / threading state ---------------------------------------------
        self.cap = None
        self.used_camera_index = -1
        self.is_demo_mode = True
        self.camera_error = ""
        self.running = False
        self._thread = None
        self._read_failures = 0
        self.demo_t0 = time.time()
        self.cam_lock = threading.RLock()    # guards camera open/close/read
        self._raw_lock = threading.Lock()
        self._latest_raw = None
        self._raw_seq = 0
        self._capture_thread = None
        self._analysis_thread = None
        self.analysis_fps = 0.0
        self.capture_fps = 0.0
        self.last_publish = time.time()
        self.lock = threading.Lock()         # guards published frame / jpeg
        self.data_lock = threading.RLock()   # guards summary + csv writes

        # ---- Analysis state --------------------------------------------------------
        self.start_time = time.time()
        self.frame_count = 0
        self.fps = 0.0
        self._fps_count = 0
        self._fps_start = time.time()
        self._reset_tracking()

        self.heart_rate_bpm = 72
        self.respiration_rate = 16
        self.spo2_percent = 98

        self.history = deque(maxlen=60)
        self.recent_activities = deque(maxlen=60)
        self.latest_frame_annotated = None
        self.latest_jpeg = None
        self.frame_id = 0

        self.summary = self._blank_summary()
        self.last_frame_log_time = 0.0
        self.frame_log_interval = 1.0
        self._start_session_files()

    # ------------------------------------------------------------------ setup helpers
    def _find_model(self, name):
        for folder in (self.base_dir, self.base_dir.parent):
            candidate = folder / name
            if candidate.exists():
                return candidate
        print(f"[WARN] {name} not found next to the app - ultralytics will try to download it.")
        return name

    def _set_device(self, device, half, label):
        self.device, self.device_label = device, label
        self.is_gpu = device != "cpu"
        self._infer = {"device": device}
        if half:
            self._infer["half"] = True
        # GPUs can afford full-size inference and a faster analysis rate; CPUs get lighter settings.
        self.pose_imgsz = 640 if self.is_gpu else 384
        self.obj_imgsz = 640 if self.is_gpu else 320
        self.obj_every_n = 5 if self.is_gpu else 10
        self.analysis_interval = 0.03 if self.is_gpu else 0.10
        print(f"[INFO] AI device: {label}" + (" (GPU acceleration ON)" if self.is_gpu else " (no GPU found - using CPU)"))

    def _warm_up(self):
        """Run one dummy inference so the first real frame is not slow (falls back to CPU if the GPU fails)."""
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        for attempt in range(2):
            try:
                self.pose_model(dummy, imgsz=self.pose_imgsz, verbose=False, **self._infer)
                self.obj_model(dummy, imgsz=self.obj_imgsz, verbose=False, **self._infer)
                return
            except Exception as exc:
                if self.is_gpu and attempt == 0:
                    print(f"[WARN] GPU inference failed ({exc}); falling back to CPU.")
                    self._set_device("cpu", False, "CPU")
                    continue
                print(f"[WARN] Model warm-up skipped: {exc}")
                return

    @staticmethod
    def _blank_summary():
        return {
            "staff_checkup_count": 0,
            "food_intake_count": 0,
            "sleep_phase_count": 0,
            "no_motion_alarm_events": 0,
            "fall_events": 0,
            "nurse_calls_count": 0,
            "total_sleep_duration_sec": 0.0,
        }

    def _reset_tracking(self):
        """Reset all per-source analysis state (used at start and whenever the source changes)."""
        now = time.time()
        self.prev_gray = None
        self.last_motion_time = now
        self.motion_score = 0.0
        self._motion_window = deque(maxlen=5)
        self._motion_peaks = deque(maxlen=90)   # (time, score) for fall detection
        self.no_motion_duration = 0.0
        self.alarm_triggered = False
        self.alarm_acknowledged = False
        self.fall_detected = False

        self.posture = "Unknown"
        self.posture_confidence = 0.0
        self.torso_angle_deg = 0.0
        self._skeleton = None
        self._posture_votes = deque(maxlen=8)
        self._last_upright_time = 0.0

        self.staff_present = False
        self.meal_activity = False
        self.rest_phase = False
        self.sleep_phase_true = False
        self._meal_raw = False

        self._staff_deb = Debouncer(on_delay=1.0, off_delay=2.5)
        self._meal_deb = Debouncer(on_delay=1.0, off_delay=3.0)
        self._sleep_deb = Debouncer(on_delay=0.0, off_delay=1.5)

        self._staff_start = None
        self._meal_start = None
        self._sleep_start = None
        self._alarm_prev = False
        self._fall_prev = False

    def _start_session_files(self):
        """Archive the previous session's logs (if any) and start clean files with correct headers."""
        had_data = False
        for f in (self.activity_csv, self.frame_csv):
            try:
                if f.exists() and f.stat().st_size > 0:
                    with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                        if sum(1 for _ in fh) > 1:
                            had_data = True
            except OSError:
                pass
        if had_data:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            archive = self.output_dir / "archive" / f"session_{stamp}"
            try:
                archive.mkdir(parents=True, exist_ok=True)
                for f in (self.activity_csv, self.frame_csv, self.summary_json):
                    if f.exists():
                        shutil.move(str(f), str(archive / f.name))
            except OSError as exc:
                print(f"[WARN] Could not archive old logs: {exc}")

        for path, cols in ((self.activity_csv, ACTIVITY_COLUMNS), (self.frame_csv, FRAME_COLUMNS)):
            with open(path, "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(cols)
        self._save_summary()

    def _save_summary(self):
        try:
            with open(self.summary_json, "w", encoding="utf-8") as fh:
                json.dump(self.summary, fh, indent=2)
        except OSError:
            pass

    @staticmethod
    def _append_csv(path, columns, row):
        try:
            with open(path, "a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore").writerow(row)
        except OSError:
            pass

    def append_activity(self, event_type, start_sec, end_sec, confidence):
        row = {
            "event_type": event_type,
            "patient_id": self.patient_id,
            "camera_id": self.camera_id,
            "ward_id": self.ward_id,
            "start_sec": round(start_sec, 2),
            "end_sec": round(end_sec, 2),
            "duration_sec": round(max(0.0, end_sec - start_sec), 2),
            "confidence": round(float(confidence), 2),
            "timestamp": time.strftime("%H:%M:%S"),
        }
        with self.data_lock:
            self.recent_activities.append(row)
            self._append_csv(self.activity_csv, ACTIVITY_COLUMNS, row)

    def _bump(self, key, amount=1):
        with self.data_lock:
            self.summary[key] = round(self.summary[key] + amount, 2)
            self._save_summary()

    # ------------------------------------------------------------------ camera handling
    @staticmethod
    def _backends():
        system = platform.system()
        names = {
            "Windows": ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"],
            "Darwin": ["CAP_AVFOUNDATION", "CAP_ANY"],
        }.get(system, ["CAP_V4L2", "CAP_ANY"])
        return [getattr(cv2, n) for n in names if hasattr(cv2, n)]

    def _try_open(self, index):
        for backend in self._backends():
            for mjpg in (True, False):      # MJPG avoids the slow raw-YUY2 mode many webcams default to
                cap = None
                try:
                    cap = cv2.VideoCapture(index, backend)
                    if not cap.isOpened():
                        cap.release()
                        break
                    if mjpg:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return cap
                    cap.release()
                except Exception:
                    if cap is not None:
                        cap.release()
        return None

    def _close_camera_locked(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def open_camera(self, prefer_index=None):
        """Open a webcam. With no argument probes cameras 0-2; falls back to simulation."""
        with self.cam_lock:
            self._close_camera_locked()
            indices = [prefer_index] if prefer_index not in (None, -1) else [0, 1, 2]
            for idx in indices:
                cap = self._try_open(int(idx))
                if cap is not None:
                    self.cap = cap
                    self.used_camera_index = int(idx)
                    self.is_demo_mode = False
                    self.camera_error = ""
                    self._read_failures = 0
                    self._latest_raw = None
                    self._reset_tracking()
                    return True
            self._enter_demo_locked()
            if prefer_index not in (None, -1):
                self.camera_error = f"Webcam #{prefer_index} could not be opened - using simulation."
            else:
                self.camera_error = "No webcam found - running built-in simulation."
            print(f"[WARN] {self.camera_error}")
            return False

    def _enter_demo_locked(self):
        self._close_camera_locked()
        self.is_demo_mode = True
        self.used_camera_index = -1
        self.demo_t0 = time.time()
        self._latest_raw = None
        self._reset_tracking()

    def switch_source(self, mode, index=0):
        """Thread-safe switch between simulation and a webcam. Returns (success, message)."""
        with self.cam_lock:
            if mode == "demo":
                self._enter_demo_locked()
                self.camera_error = ""
                return True, "Simulation mode active."
            ok = self.open_camera(prefer_index=int(index))
            if ok:
                return True, f"Webcam #{self.used_camera_index} active."
            return False, self.camera_error

    # ------------------------------------------------------------------ simulation
    def _demo_state(self, t):
        """Scripted 45 s scenario used by simulation mode (t = seconds since demo start)."""
        cycle = t % DEMO_CYCLE_SEC
        if cycle < 14.0:      # sitting up, moving around
            return dict(cycle=cycle, posture="Sitting", angle=82.5,
                        motion=3.2 + 1.2 * float(np.sin(t * 2.1)), staff=False, meal=False)
        if cycle < 36.0:      # lying down: rests, falls asleep, then stops moving (alarm after threshold)
            return dict(cycle=cycle, posture="Lying Down", angle=18.0, motion=0.35,
                        staff=False, meal=False)
        # nurse arrives with a drink, patient sits up
        return dict(cycle=cycle, posture="Sitting", angle=82.5,
                    motion=4.0 + 1.0 * float(np.sin(t * 2.7)), staff=True, meal=cycle >= 38.0)

    def _generate_synthetic_frame(self, t):
        w, h = self.frame_width, self.frame_height
        frame = np.full((h, w, 3), 22, dtype=np.uint8)
        cv2.rectangle(frame, (0, int(h * 0.65)), (w, h), (32, 38, 48), -1)
        bx1, by1, bx2, by2 = 110, 210, 530, 420
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (60, 68, 80), -1)
        cv2.rectangle(frame, (bx1 + 10, by1 + 10), (bx2 - 10, by2 - 15), (130, 140, 155), -1)
        cv2.rectangle(frame, (bx1 + 20, by1 + 20), (bx1 + 100, by1 + 95), (210, 215, 225), -1)

        st = self._demo_state(t)
        cycle = st["cycle"]
        skin, shirt = (190, 170, 160), (80, 110, 140)
        if st["posture"] == "Sitting":
            px = bx1 + 110
            sway = int(np.sin(t * 2.1) * 4) if cycle < 14.0 else 0
            cv2.circle(frame, (px + 40 + sway, 160), 26, skin, -1)
            cv2.rectangle(frame, (px + 10, 186), (px + 70, 310), shirt, -1)
            cv2.line(frame, (px + 15, 200), (px - 15, 260 + sway), skin, 6)
            cv2.line(frame, (px + 65, 200), (px + 95, 255 - sway), skin, 6)
            if st["staff"]:
                nx = bx2 - 40
                cv2.circle(frame, (nx, 145), 22, (200, 185, 175), -1)
                cv2.rectangle(frame, (nx - 20, 167), (nx + 20, 330), (170, 120, 50), -1)
                cv2.putText(frame, "Nurse On-Duty", (nx - 55, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 40), 2)
            if st["meal"]:
                cv2.rectangle(frame, (px + 88, 230), (px + 108, 265), (0, 210, 255), -1)
        else:
            breath = int(np.sin(t * 1.6) * 2) if cycle < 28.0 else 0
            cv2.circle(frame, (bx1 + 65, by1 + 55), 24, skin, -1)
            cv2.rectangle(frame, (bx1 + 95, by1 + 40 + breath), (bx2 - 40, by2 - 60), shirt, -1)

        noise = np.random.normal(0, 1.2, frame.shape).astype(np.int16)
        return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ posture
    def _classify_posture_and_draw_skeleton(self, frame, kp, bbox):
        """Return (posture, confidence) from a YOLOv8-Pose result for one person."""
        kps = kp.xy[0].cpu().numpy()
        confs = kp.conf[0].cpu().numpy() if kp.conf is not None else np.ones(17)

        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        bbox_aspect = bw / bh
        elongation = max(bw, bh) / min(bw, bh)
        T = 0.35

        head_pts = [kps[i] for i in range(5) if confs[i] > T]
        if head_pts:
            head_x = float(np.mean([p[0] for p in head_pts]))
            head_y = float(np.mean([p[1] for p in head_pts]))
        else:
            head_x, head_y = (x1 + x2) / 2.0, y1 + bh * 0.18

        sh = [kps[i] for i in (5, 6) if confs[i] > T]
        if sh:
            mid_sh_x = float(np.mean([p[0] for p in sh]))
            mid_sh_y = float(np.mean([p[1] for p in sh]))
        else:
            mid_sh_x, mid_sh_y = (x1 + x2) / 2.0, y1 + bh * 0.35

        hips = [kps[i] for i in (11, 12) if confs[i] > T]
        has_hips = bool(hips)
        if has_hips:
            mid_hip_x = float(np.mean([p[0] for p in hips]))
            mid_hip_y = float(np.mean([p[1] for p in hips]))
        else:
            mid_hip_x, mid_hip_y = (x1 + x2) / 2.0, y2

        lower = [float(kps[i][1]) for i in (13, 14, 15, 16) if confs[i] > T]
        has_lower_body = bool(lower)

        # Spine angle from horizontal (0 = flat, 90 = upright)
        if has_hips and abs(mid_hip_y - mid_sh_y) > 15:
            torso_angle = float(np.degrees(np.arctan2(abs(mid_hip_y - mid_sh_y), max(1.0, abs(mid_sh_x - mid_hip_x)))))
        else:
            torso_angle = float(np.degrees(np.arctan2(max(0.0, mid_sh_y - head_y), max(1.0, abs(head_x - mid_sh_x)))))
        self.torso_angle_deg = round(torso_angle, 1)

        head_above = (mid_sh_y - head_y) > 12.0

        if self.camera_angle == "overhead":
            # Top-down view: vertical geometry is unreliable; a lying person looks elongated.
            if elongation >= 1.5:
                posture, conf = "Lying Down", 0.80
            else:
                posture, conf = "Sitting", 0.72
        elif head_above and torso_angle >= 45.0:
            if has_lower_body:
                hip_to_low = max(lower) - mid_hip_y
                if hip_to_low > bh * 0.30 and bbox_aspect < 0.65:
                    posture, conf = "Standing", 0.94
                else:
                    posture, conf = "Sitting", 0.92
            else:
                posture, conf = "Sitting", 0.95
        elif torso_angle < 38.0 or (not head_above and bbox_aspect > 1.15):
            posture, conf = "Lying Down", 0.93
        elif bbox_aspect >= 1.25 and not head_above:
            posture, conf = "Lying Down", 0.88
        elif torso_angle > 40.0:
            posture, conf = "Sitting (Reclined)", 0.86
        else:
            posture, conf = "Lying Down", 0.85

        links = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
                 (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
        lines = [((int(kps[a][0]), int(kps[a][1])), (int(kps[b][0]), int(kps[b][1])))
                 for a, b in links if confs[a] > 0.4 and confs[b] > 0.4]
        points = [(int(kps[i][0]), int(kps[i][1])) for i in range(17) if confs[i] > 0.4]
        self._skeleton = (lines, points, time.time())
        return posture, conf

    def _smooth_posture(self, raw):
        self._posture_votes.append(raw)
        return Counter(self._posture_votes).most_common(1)[0][0]

    # ------------------------------------------------------------------ core pipeline
    def process_frame(self, frame):
        self.frame_count += 1
        now = time.time()
        ts = now - self.start_time
        demo = self.is_demo_mode
        demo_state = self._demo_state(now - self.demo_t0) if demo else None

        # 1. Motion (robust: median of last 5 frames so a single glitchy frame can't reset the timer)
        if demo:
            motion = float(demo_state["motion"])
        else:
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                motion = float(cv2.absdiff(self.prev_gray, gray).mean())
            else:
                motion = 0.0
            self.prev_gray = gray
        self.motion_score = motion
        self._motion_window.append(motion)
        self._motion_peaks.append((now, motion))
        if float(np.median(self._motion_window)) > self.motion_threshold:
            self.last_motion_time = now
            self.alarm_acknowledged = False
        self.no_motion_duration = max(0.0, now - self.last_motion_time)
        self.alarm_triggered = (self.no_motion_duration >= self.no_motion_alert_seconds) and not self.alarm_acknowledged

        # 2. Detection / posture
        person_boxes = []
        raw_posture, posture_conf = "Out of Bed / Not Detected", 0.90
        staff_raw = False

        if demo:
            raw_posture, posture_conf = demo_state["posture"], 0.93
            self.torso_angle_deg = demo_state["angle"]
            staff_raw = demo_state["staff"]
            self._meal_raw = demo_state["meal"]
        else:
            pose_results = self.pose_model(frame, imgsz=self.pose_imgsz, verbose=False, **self._infer)
            if pose_results and pose_results[0].boxes is not None and len(pose_results[0].boxes) > 0:
                r = pose_results[0]
                boxes = r.boxes.xyxy.cpu().numpy()
                for i, box in enumerate(boxes):
                    kp = r.keypoints[i] if r.keypoints is not None and len(r.keypoints) > i else None
                    person_boxes.append({"box": box, "kps": kp})

            if self.frame_count % self.obj_every_n == 1:
                self._meal_raw = self._detect_meal(frame, person_boxes)

            if person_boxes:
                primary = max(person_boxes, key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]))
                if primary["kps"] is not None:
                    raw_posture, posture_conf = self._classify_posture_and_draw_skeleton(frame, primary["kps"], primary["box"])
                else:
                    raw_posture, posture_conf = "Sitting", 0.85
                staff_raw = len(person_boxes) >= 2
            else:
                self.torso_angle_deg = 0.0
                self._skeleton = None

        if raw_posture in ("Sitting", "Standing", "Sitting (Reclined)"):
            self._last_upright_time = now
        self.posture = self._smooth_posture(raw_posture)
        self.posture_confidence = posture_conf

        # Fall: upright -> lying within 2.5 s with a burst of motion in between (webcam mode only)
        if (not demo and "Lying" in self.posture and not self.fall_detected
                and self._last_upright_time > 0 and (now - self._last_upright_time) < 2.5):
            peak = max((s for t_, s in self._motion_peaks if now - t_ < 2.5), default=0.0)
            if peak > max(4.5, self.motion_threshold * 2):
                self.fall_detected = True

        # 3. Stable flags
        self.staff_present = self._staff_deb.update(staff_raw, now)
        self.meal_activity = self._meal_deb.update(self._meal_raw, now)
        self.rest_phase = self.no_motion_duration >= 1.5
        sleep_raw = (self.no_motion_duration >= 5.0) and ("Lying" in self.posture or "Reclined" in self.posture)
        self.sleep_phase_true = self._sleep_deb.update(sleep_raw, now)

        # 4. Simulated vitals (derived from activity - NOT real measurements)
        if "Lying" in self.posture or self.sleep_phase_true:
            self.heart_rate_bpm = int(64 + np.sin(now * 0.2) * 4)
            self.respiration_rate = 14
        elif self.motion_score > 3.0 or self.posture == "Standing":
            self.heart_rate_bpm = int(88 + np.sin(now * 0.5) * 6)
            self.respiration_rate = 20
        else:
            self.heart_rate_bpm = int(74 + np.sin(now * 0.3) * 3)
            self.respiration_rate = 16
        self.spo2_percent = int(round(98 + np.sin(now * 0.07)))

        # 5. Event transitions (rows are written when an event ends so durations are real)
        if self.staff_present and self._staff_start is None:
            self._staff_start = ts
        elif not self.staff_present and self._staff_start is not None:
            self.append_activity("staff_checkup", self._staff_start, ts, 0.90)
            self._bump("staff_checkup_count")
            self._staff_start = None

        if self.meal_activity and self._meal_start is None:
            self._meal_start = ts
        elif not self.meal_activity and self._meal_start is not None:
            self.append_activity("food_intake", self._meal_start, ts, 0.85)
            self._bump("food_intake_count")
            self._meal_start = None

        if self.sleep_phase_true and self._sleep_start is None:
            self._sleep_start = ts
        elif not self.sleep_phase_true and self._sleep_start is not None:
            dur = ts - self._sleep_start
            self.append_activity("sleep_phase", self._sleep_start, ts, 1.0)
            self._bump("sleep_phase_count")
            self._bump("total_sleep_duration_sec", float(dur))
            self._sleep_start = None

        if self.alarm_triggered and not self._alarm_prev:
            self.append_activity("no_motion_alarm", max(0.0, ts - self.no_motion_duration), ts, 1.0)
            self._bump("no_motion_alarm_events")
        if self.fall_detected and not self._fall_prev:
            self.append_activity("fall_detected", ts, ts + 2.0, 0.95)
            self._bump("fall_events")
        self._alarm_prev = self.alarm_triggered
        self._fall_prev = self.fall_detected

        # 6. Periodic logging + chart history (1 Hz)
        if now - self.last_frame_log_time >= self.frame_log_interval:
            self.last_frame_log_time = now
            row = {
                "timestamp_sec": round(ts, 2), "patient_id": self.patient_id, "camera_id": self.camera_id,
                "posture": self.posture, "torso_angle": self.torso_angle_deg, "heart_rate": self.heart_rate_bpm,
                "rest_phase": self.rest_phase, "sleep_phase_true": self.sleep_phase_true,
                "staff_present": self.staff_present, "meal_activity": self.meal_activity,
                "motion_score": round(self.motion_score, 2),
                "no_motion_duration_sec": round(self.no_motion_duration, 2),
                "alarm_triggered": self.alarm_triggered,
            }
            with self.data_lock:
                self._append_csv(self.frame_csv, FRAME_COLUMNS, row)
                self.history.append({
                    "time": time.strftime("%H:%M:%S"),
                    "motion": round(self.motion_score, 2),
                    "no_motion_sec": round(self.no_motion_duration, 1),
                    "heart_rate": self.heart_rate_bpm,
                    "torso_angle": self.torso_angle_deg,
                    "alarm": 1 if self.alarm_triggered else 0,
                })

        return self.render(frame)

    def render(self, frame):
        """Draw the latest skeleton + HUD onto a (fresh) frame. Cheap, so it can run at camera speed."""
        sk = self._skeleton
        if self.show_skeleton and sk is not None and time.time() - sk[2] < 1.0:
            for p1, p2 in sk[0]:
                cv2.line(frame, p1, p2, (0, 255, 180), 2, cv2.LINE_AA)
            for pt in sk[1]:
                cv2.circle(frame, pt, 4, (0, 210, 255), -1, cv2.LINE_AA)
        return self._render_medical_hud(frame)

    def _detect_meal(self, frame, person_boxes):
        """Food/drink item close to a detected person (avoids background clutter)."""
        if not person_boxes:
            return False
        food = {"bottle", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
                "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "wine glass"}
        res = self.obj_model(frame, imgsz=self.obj_imgsz, verbose=False, **self._infer)
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return False
        names = self.obj_model.names
        boxes = res[0].boxes.xyxy.cpu().numpy()
        clss = res[0].boxes.cls.cpu().numpy().astype(int)
        for box, cid in zip(boxes, clss):
            if str(names.get(int(cid), "")).lower() not in food:
                continue
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            for p in person_boxes:
                px1, py1, px2, py2 = p["box"]
                mx, my = (px2 - px1) * 0.35, (py2 - py1) * 0.35
                if px1 - mx <= cx <= px2 + mx and py1 - my <= cy <= py2 + my:
                    return True
        return False

    # ------------------------------------------------------------------ HUD
    @staticmethod
    def _put_right(img, text, y, scale, color, thick=1, margin=12, font=cv2.FONT_HERSHEY_SIMPLEX):
        (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.putText(img, text, (img.shape[1] - tw - margin, y), font, scale, color, thick, cv2.LINE_AA)

    def _render_medical_hud(self, frame):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 58), (14, 20, 28), -1)

        badge = "SIMULATION" if self.is_demo_mode else f"CAM #{self.used_camera_index}"
        cv2.putText(overlay, f"CAREPULSE AI [{badge}]", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 235, 255), 2, cv2.LINE_AA)
        info = f"{self.patient_id} | {self.ward_id} - {self.room_id}"
        cv2.putText(overlay, info[:48], (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 200, 215), 1, cv2.LINE_AA)

        col = (0, 225, 120) if "Sit" in self.posture else ((0, 210, 255) if "Stand" in self.posture else (0, 160, 255))
        self._put_right(overlay, f"{self.posture} ({self.torso_angle_deg:.0f} deg)", 24, 0.5, col, 2)
        self._put_right(overlay, f"Motion {self.motion_score:.1f} | Still {self.no_motion_duration:.1f}s", 46, 0.44, (220, 220, 220), 1)

        if self.alarm_triggered:
            flash = int(time.time() * 4) % 2 == 0
            cv2.rectangle(overlay, (0, h - 50), (w, h), (20, 20, 220) if flash else (0, 0, 180), -1)
            cv2.putText(overlay, f"CRITICAL: NO MOTION FOR {self.no_motion_duration:.0f}s - ATTEND IMMEDIATELY",
                        (14, h - 18), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        elif self.fall_detected:
            cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 100, 255), -1)
            cv2.putText(overlay, "WARNING: SUDDEN FALL / COLLAPSE DETECTED",
                        (14, h - 18), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(overlay, (0, h - 34), (w, h), (16, 22, 30), -1)
            flags = []
            if self.sleep_phase_true:
                flags.append("SLEEP PHASE")
            elif self.rest_phase:
                flags.append("RESTING")
            if self.staff_present:
                flags.append("NURSE PRESENT")
            if self.meal_activity:
                flags.append("MEAL INTAKE")
            cv2.putText(overlay, " | ".join(flags) if flags else "CONTINUOUS SAFETY MONITORING ACTIVE",
                        (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 240, 180), 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        return frame

    # ------------------------------------------------------------------ main loop
    def _publish(self, frame):
        """Analyse one frame, encode it and make it available to the stream."""
        return self._encode_publish(self.process_frame(frame))

    def _encode_publish(self, annotated):
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        with self.lock:
            self.latest_frame_annotated = annotated
            if ok:
                self.latest_jpeg = buf.tobytes()
                self.frame_id += 1
        self.last_publish = time.time()
        self._fps_count += 1
        if time.time() - self._fps_start >= 1.0:
            self.fps = self._fps_count / (time.time() - self._fps_start)
            self._fps_count, self._fps_start = 0, time.time()
        return annotated

    @staticmethod
    def _fit(raw, width):
        h, w = raw.shape[:2]
        if w != width:
            raw = cv2.resize(raw, (width, max(1, int(h * width / w))))
        return raw

    def step(self):
        """Synchronous grab + analyse (used by the desktop window). Returns the annotated frame."""
        t0 = time.time()
        frame = None
        with self.cam_lock:
            if self.is_demo_mode or self.cap is None:
                if not self.is_demo_mode:
                    self.is_demo_mode = True
                    self.demo_t0 = time.time()
                frame = self._generate_synthetic_frame(time.time() - self.demo_t0)
            else:
                ok, raw = self.cap.read()
                if ok and raw is not None:
                    self._read_failures = 0
                    frame = self._fit(raw, self.frame_width)
                else:
                    self._read_failures += 1
                    if self._read_failures >= 45:
                        self._enter_demo_locked()
                        self.camera_error = "Webcam stopped sending frames - switched to simulation."
        if frame is None:
            time.sleep(0.02)
            return None
        annotated = self._publish(frame)
        if self.is_demo_mode:
            time.sleep(max(0.0, 0.04 - (time.time() - t0)))
        return annotated

    def _capture_loop(self):
        """Reads the webcam continuously so the AI always works on the NEWEST frame (no lag build-up)."""
        fails = 0
        cap_n, cap_t0 = 0, time.time()
        while self.running:
            with self.cam_lock:
                cap = None if self.is_demo_mode else self.cap
                ok, raw = (cap.read() if cap is not None else (None, None))
            if cap is None:
                time.sleep(0.05)
                continue
            if ok and raw is not None:
                fails = 0
                cap_n += 1
                if time.time() - cap_t0 >= 2.0:
                    self.capture_fps = cap_n / (time.time() - cap_t0)
                    cap_n, cap_t0 = 0, time.time()
                raw = self._fit(raw, self.frame_width)
                with self._raw_lock:
                    self._latest_raw = raw
                    self._raw_seq += 1
            else:
                fails += 1
                time.sleep(0.02)
                if fails >= 45:     # camera hiccup: try to reopen once, otherwise fall back to simulation
                    fails = 0
                    idx = self.used_camera_index
                    print(f"[WARN] Webcam #{idx} stopped sending frames - reopening...")
                    if not self.open_camera(prefer_index=idx):
                        self.camera_error = "Webcam stopped sending frames - switched to simulation."

    def _analysis_loop(self):
        """AI analysis (pose, motion, alarms) on the newest webcam frame, independent of video speed."""
        last_seq = -1
        n, t0 = 0, time.time()
        while self.running:
            try:
                if self.is_demo_mode:
                    time.sleep(0.05)
                    continue
                with self._raw_lock:
                    raw, seq = self._latest_raw, self._raw_seq
                if raw is None or seq == last_seq:
                    time.sleep(0.005)
                    continue
                last_seq = seq
                t_a = time.time()
                self.process_frame(raw.copy())
                n += 1
                # leave CPU time for video + web server instead of running the AI flat out
                time.sleep(max(0.0, self.analysis_interval - (time.time() - t_a)))
                if time.time() - t0 >= 2.0:
                    self.analysis_fps = n / (time.time() - t0)
                    n, t0 = 0, time.time()
            except Exception as exc:
                print(f"[ERROR] Analysis error: {exc}")
                time.sleep(0.2)

    def run_loop(self):
        self.running = True
        self.open_camera()
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="carepulse-capture")
        self._capture_thread.start()
        self._analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True, name="carepulse-analysis")
        self._analysis_thread.start()
        last_seq = -1
        while self.running:
            try:
                if self.is_demo_mode:
                    t0 = time.time()
                    self._publish(self._generate_synthetic_frame(t0 - self.demo_t0))
                    time.sleep(max(0.0, 0.04 - (time.time() - t0)))    # ~25 fps
                else:
                    with self._raw_lock:
                        raw, seq = self._latest_raw, self._raw_seq
                    if raw is None or seq == last_seq:
                        time.sleep(0.005)
                        continue
                    last_seq = seq
                    t0 = time.time()
                    self._encode_publish(self.render(raw.copy()))   # live video at camera speed
                    time.sleep(max(0.0, 1 / 30.0 - (time.time() - t0)))   # cap at 30 fps to save CPU
            except Exception as exc:   # never let the monitor thread die
                print(f"[ERROR] Frame processing error: {exc}")
                time.sleep(0.2)
        with self.cam_lock:
            self._close_camera_locked()

    def start_background(self):
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._thread = threading.Thread(target=self.run_loop, daemon=True, name="carepulse-monitor")
        self._thread.start()
        return self._thread

    def ensure_alive(self):
        """Watchdog (called every few seconds by the server): revive stalled threads / a hung webcam."""
        if not self.running:
            return
        if self._thread is None or not self._thread.is_alive():
            print("[WATCHDOG] Monitor thread was not running - restarting it.")
            self._thread = None
            self.start_background()
            return
        if self.is_demo_mode or time.time() - self.last_publish < 8.0:
            return
        print("[WATCHDOG] No new video frames for 8 s - recovering the camera...")
        if self.cam_lock.acquire(timeout=2):
            try:
                idx = max(0, self.used_camera_index)
                self.last_publish = time.time()
            finally:
                self.cam_lock.release()
            self.open_camera(prefer_index=idx)
        else:   # the camera driver is stuck inside a read() call: keep the dashboard & alarms alive on simulation
            self.is_demo_mode = True
            self.demo_t0 = time.time()
            self.camera_error = "Camera driver stopped responding - switched to simulation. Restart the app to use the webcam again."
            self.last_publish = time.time()

    def stop(self):
        self.running = False
        for t in (self._thread, self._capture_thread, self._analysis_thread):
            if t is not None and t.is_alive():
                t.join(timeout=3)
        with self.cam_lock:
            self._close_camera_locked()

    # ------------------------------------------------------------------ actions
    def capture_snapshot(self):
        with self.lock:
            frame = None if self.latest_frame_annotated is None else self.latest_frame_annotated.copy()
        if frame is None:
            return None, None
        safe_id = "".join(c for c in self.patient_id if c.isalnum() or c in "-_") or "patient"
        filename = f"snapshot_{safe_id}_{int(time.time())}.jpg"
        path = self.snapshots_dir / filename
        if not cv2.imwrite(str(path), frame):
            return None, None
        return filename, path

    def trigger_nurse_call(self):
        now_sec = time.time() - self.start_time
        self.append_activity("nurse_call", now_sec, now_sec + 2.0, 1.0)
        self._bump("nurse_calls_count")

    def acknowledge_alarm(self):
        self.alarm_acknowledged = True
        self.alarm_triggered = False
        self.fall_detected = False

    # ------------------------------------------------------------------ queries
    def get_status(self):
        return {
            "patient_id": self.patient_id,
            "patient_name": self.patient_name,
            "patient_age": self.patient_age,
            "condition": self.condition,
            "camera_id": self.camera_id,
            "ward_id": self.ward_id,
            "room_id": self.room_id,
            "posture": self.posture,
            "posture_confidence": round(self.posture_confidence * 100, 1),
            "torso_angle_deg": self.torso_angle_deg,
            "motion_score": round(self.motion_score, 2),
            "no_motion_duration_sec": round(self.no_motion_duration, 1),
            "no_motion_alert_seconds": self.no_motion_alert_seconds,
            "alarm_triggered": self.alarm_triggered,
            "alarm_acknowledged": self.alarm_acknowledged,
            "fall_detected": self.fall_detected,
            "heart_rate_bpm": self.heart_rate_bpm,
            "respiration_rate": self.respiration_rate,
            "spo2_percent": self.spo2_percent,
            "staff_present": self.staff_present,
            "meal_activity": self.meal_activity,
            "rest_phase": self.rest_phase,
            "sleep_phase_true": self.sleep_phase_true,
            "fps": round(self.fps, 1),
            "is_demo_mode": self.is_demo_mode,
            "used_camera_index": self.used_camera_index,
            "camera_error": self.camera_error,
            "camera_angle": self.camera_angle,
            "show_skeleton": self.show_skeleton,
            "uptime_sec": round(time.time() - self.start_time, 1),
            "analysis_fps": round(self.analysis_fps, 1),
            "capture_fps": round(self.capture_fps, 1),
            "device": self.device_label,
            "is_gpu": self.is_gpu,
            "frame_id": self.frame_id,
            "frame_age_sec": round(time.time() - self.last_publish, 1),
        }

    def get_summary(self):
        with self.data_lock:
            return dict(self.summary)

    def get_activities(self):
        with self.data_lock:
            return list(self.recent_activities)

    def get_history(self):
        with self.data_lock:
            return list(self.history)

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg, self.frame_id
