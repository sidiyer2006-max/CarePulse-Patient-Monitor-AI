"""
CarePulse AI - Patient Activity & Safety Monitor: Flask web server.
MJPEG live stream + REST API + log downloads.

Run:   python app.py            (local only, http://127.0.0.1:5000)
       python app.py --lan      (also reachable from other devices on your network)
"""

import argparse
import hmac
import io
import os
import secrets
import socket
import threading
import time
import webbrowser
import zipfile
from pathlib import Path

from flask import (Flask, Response, jsonify, redirect, render_template, request, send_file,
                   send_from_directory, session)
from werkzeug.security import check_password_hash, generate_password_hash

from monitor_core import PatientMonitorEngine

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.config["JSON_SORT_KEYS"] = False

# ------------------------------------------------------------------ authentication
# Default login: admin / civil  (override with the CAREPULSE_USER / CAREPULSE_PASSWORD environment variables)
AUTH_USER = os.environ.get("CAREPULSE_USER", "admin")
AUTH_PASSWORD_HASH = generate_password_hash(os.environ.get("CAREPULSE_PASSWORD", "civil"))


def _load_secret_key():
    """Persist the session-signing key so logins survive an app restart."""
    key_file = BASE_DIR / ".secret_key"
    try:
        if key_file.exists():
            key = key_file.read_text().strip()
            if len(key) >= 32:
                return key
        key = secrets.token_hex(32)
        key_file.write_text(key)
        return key
    except OSError:
        return secrets.token_hex(32)


app.secret_key = _load_secret_key()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                  SESSION_COOKIE_NAME="carepulse_session", PERMANENT_SESSION_LIFETIME=12 * 3600)

_LOGIN_FAILS = {}            # ip -> (failed_count, locked_until)
MAX_FAILS, LOCK_SECONDS = 5, 30
PUBLIC_ENDPOINTS = {"login", "static", "health"}


@app.before_request
def require_login():
    if request.endpoint in PUBLIC_ENDPOINTS or session.get("auth") is True:
        return None
    if request.path.startswith(("/api/", "/video_feed", "/snapshots/", "/download/")):
        return jsonify({"success": False, "message": "Login required."}), 401
    return redirect("/login")


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("auth") is True:
        return redirect("/")
    error = ""
    if request.method == "POST":
        ip = request.remote_addr or "?"
        fails, locked_until = _LOGIN_FAILS.get(ip, (0, 0.0))
        if time.time() < locked_until:
            error = f"Too many attempts. Try again in {int(locked_until - time.time()) + 1} seconds."
        else:
            user = request.form.get("username", "").strip()
            pwd = request.form.get("password", "")
            user_ok = hmac.compare_digest(user.encode(), AUTH_USER.encode())
            pwd_ok = check_password_hash(AUTH_PASSWORD_HASH, pwd)     # always evaluated (no timing leak)
            if user_ok and pwd_ok:
                _LOGIN_FAILS.pop(ip, None)
                session.clear()
                session["auth"] = True
                session.permanent = True
                nxt = request.args.get("next", "/")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
            fails += 1
            _LOGIN_FAILS[ip] = (fails, time.time() + LOCK_SECONDS if fails >= MAX_FAILS else 0.0)
            if fails >= MAX_FAILS:
                _LOGIN_FAILS[ip] = (0, time.time() + LOCK_SECONDS)
            error = "Incorrect username or password."
    return render_template("login.html", error=error), (401 if error else 200)


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

engine = PatientMonitorEngine(base_dir=BASE_DIR)
engine.start_background()
APP_VERSION = "3.0"


def _watchdog():
    while True:
        time.sleep(3)
        try:
            engine.ensure_alive()
        except Exception as exc:
            print(f"[WATCHDOG] error: {exc}")


threading.Thread(target=_watchdog, daemon=True, name="carepulse-watchdog").start()

DOWNLOADABLE = {"activity_log.csv", "frame_log.csv", "summary.json"}
PACKAGE_EXCLUDE_DIRS = {"__pycache__", ".venv", "venv", "snapshots", "archive", ".git"}


@app.after_request
def no_cache_api(resp):
    if request.path.startswith("/api/") or request.path == "/video_feed":
        resp.headers["Cache-Control"] = "no-store"
    return resp


MAX_STREAM_FPS = 25.0


def generate_video_stream():
    """MJPEG generator. Ends itself if the engine stalls so the browser can reconnect cleanly."""
    last_id = -1
    last_sent = time.time()
    min_gap = 1.0 / MAX_STREAM_FPS
    while True:
        frame, frame_id = engine.get_jpeg()
        now = time.time()
        if frame is not None and frame_id != last_id and now - last_sent >= min_gap:
            last_id, last_sent = frame_id, now
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
        else:
            if now - last_sent > 20:      # nothing new for 20 s -> let the client reconnect
                return
            time.sleep(0.01)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    resp = Response(generate_video_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "version": APP_VERSION, "frame_id": engine.frame_id, "frame_age_sec": round(time.time() - engine.last_publish, 1)})


@app.route("/api/status")
def get_status():
    return jsonify(engine.get_status())


@app.route("/api/summary")
def get_summary():
    return jsonify(engine.get_summary())


@app.route("/api/activities")
def get_activities():
    return jsonify(engine.get_activities())


@app.route("/api/history")
def get_history():
    return jsonify(engine.get_history())


@app.route("/api/alarm/acknowledge", methods=["POST"])
def acknowledge_alarm():
    engine.acknowledge_alarm()
    return jsonify({"success": True, "message": "Alarm and critical flags acknowledged."})


@app.route("/api/nurse_call", methods=["POST"])
def nurse_call():
    engine.trigger_nurse_call()
    return jsonify({"success": True, "message": "Nurse call dispatched to station."})


@app.route("/api/snapshot", methods=["POST"])
def take_snapshot():
    fname, _ = engine.capture_snapshot()
    if fname:
        return jsonify({"success": True, "filename": fname, "url": f"/snapshots/{fname}"})
    return jsonify({"success": False, "message": "Snapshot capture failed (no frame yet)."}), 500


@app.route("/snapshots/<path:filename>")
def view_snapshot(filename):
    return send_from_directory(engine.snapshots_dir, filename)


@app.route("/api/skeleton/toggle", methods=["POST"])
def toggle_skeleton():
    engine.show_skeleton = not engine.show_skeleton
    return jsonify({"success": True, "show_skeleton": engine.show_skeleton})


def _settings_payload():
    return {
        "no_motion_alert_seconds": engine.no_motion_alert_seconds,
        "motion_threshold": engine.motion_threshold,
        "patient_id": engine.patient_id,
        "patient_name": engine.patient_name,
        "patient_age": engine.patient_age,
        "condition": engine.condition,
        "ward_id": engine.ward_id,
        "room_id": engine.room_id,
        "camera_angle": engine.camera_angle,
    }


def _clean_text(value, limit=60):
    return " ".join(str(value).split())[:limit]


@app.route("/api/settings", methods=["GET", "POST"])
def settings():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        try:
            if "no_motion_alert_seconds" in data:
                engine.no_motion_alert_seconds = min(300.0, max(3.0, float(data["no_motion_alert_seconds"])))
            if "motion_threshold" in data:
                engine.motion_threshold = min(20.0, max(0.1, float(data["motion_threshold"])))
            if "patient_age" in data and str(data["patient_age"]).strip() != "":
                engine.patient_age = min(130, max(0, int(float(data["patient_age"]))))
        except (TypeError, ValueError):
            return jsonify({"success": False, "message": "Invalid numeric value in settings."}), 400
        for key, attr in (("patient_id", "patient_id"), ("patient_name", "patient_name"),
                          ("condition", "condition"), ("ward_id", "ward_id"), ("room_id", "room_id")):
            if data.get(key) and _clean_text(data[key]):
                setattr(engine, attr, _clean_text(data[key]))
        if data.get("camera_angle") in ("desk", "overhead"):
            engine.camera_angle = data["camera_angle"]
        return jsonify({"success": True, "settings": _settings_payload()})
    return jsonify(_settings_payload())


@app.route("/api/camera/mode", methods=["POST"])
def switch_camera_mode():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode")
    try:
        index = int(data.get("index", 0))
    except (TypeError, ValueError):
        index = 0
    if mode not in ("demo", "camera"):
        return jsonify({"success": False, "message": "mode must be 'demo' or 'camera'"}), 400
    success, message = engine.switch_source(mode, index)
    return jsonify({"success": success, "message": message, "mode": "demo" if engine.is_demo_mode else "camera",
                    "used_index": engine.used_camera_index})


def build_package_zip():
    """Zip the whole runnable project (code, models, UI) for sharing."""
    buf = io.BytesIO()
    root_name = "CarePulse_v3"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in BASE_DIR.rglob("*"):
            rel = path.relative_to(BASE_DIR)
            if path.is_dir() or any(part in PACKAGE_EXCLUDE_DIRS for part in rel.parts):
                continue
            if rel.parts[0] == "output" and path.suffix in (".csv", ".json"):
                continue  # don't ship this session's patient logs
            if path.suffix == ".pyc":
                continue
            zf.write(path, f"{root_name}/{rel.as_posix()}")
    buf.seek(0)
    return buf


@app.route("/download/<path:filename>")
def download_file(filename):
    if filename == "whatsapp-package":
        return send_file(build_package_zip(), as_attachment=True,
                         download_name="CarePulse_Patient_Monitor_AI.zip", mimetype="application/zip")
    if filename in DOWNLOADABLE:
        return send_from_directory(engine.output_dir, filename, as_attachment=True)
    return jsonify({"success": False, "message": "File not found."}), 404


def find_free_port(preferred, host):
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CarePulse AI web dashboard")
    parser.add_argument("--lan", action="store_true", help="listen on all network interfaces")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    port = find_free_port(args.port, host)
    url = f"http://127.0.0.1:{port}"
    print("\n" + "=" * 65)
    print(f"   CAREPULSE AI MONITOR v{APP_VERSION} IS RUNNING")
    print(f"   Open in your browser:  {url}")
    if args.lan:
        print("   WARNING: --lan exposes the live video feed to your whole network.")
    print("   Press Ctrl+C to stop.")
    print("=" * 65 + "\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        try:
            from waitress import serve   # production-grade server: stable for long-running video streams
            serve(app, host=host, port=port, threads=24, send_bytes=1, channel_timeout=300,
                  connection_limit=200, cleanup_interval=10, ident="CarePulse")
        except ImportError:
            print("[WARN] 'waitress' not installed - using the basic Flask server.")
            app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
    finally:
        engine.stop()
