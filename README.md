# CarePulse AI - Hospital Patient Activity & Safety Monitor

Real-time patient monitoring demo built with **YOLOv8-Pose**, **YOLOv8**, **OpenCV** and **Flask**:
posture detection (sitting / lying / standing), motion & inactivity alarm, fall/collapse alert,
staff-visit / meal / sleep event logging, and a live web dashboard.

> **Demonstration software - not a certified medical device.** Heart rate, SpO2 and respiration
> numbers are *simulated* from the activity state and are not real measurements.

---

> **Version 3.0** - the page header must say `v3.0 AI-Pose`. If it says v2.4 you are still running an old copy: close it and start this folder instead.

## Quick start (one click)

1. Install **Python 3.10 - 3.12** from https://www.python.org/downloads/
   (Windows: tick **"Add python.exe to PATH"**).
2. Unzip this folder anywhere.
3. Start it:
   - **Windows:** double-click `start_website.bat`
   - **macOS:** double-click `start_website.command` (first time: right-click -> Open)
   - **Linux:** `./start_website.sh`
4. The first run creates a private environment and installs the packages automatically
   (internet needed **once**, a few minutes). Your browser opens at **http://localhost:5000**.

No webcam? It starts in **Simulation mode** automatically - a scripted 45-second scenario
(sitting -> lying/sleep -> inactivity alarm -> nurse visit with a drink) so every feature can be seen.

Optional desktop window instead of the browser: `start_desktop.bat` / `.command` / `.sh`
(keys: `Q` quit, `A` acknowledge, `D` webcam <-> simulation, `S` snapshot, `K` skeleton).

Command line: `python run.py [web|desktop] [--lan] [--port 5000] [--no-browser]`
`--lan` makes the dashboard reachable from other devices on your network (it is local-only by default,
because the live video is not password protected).

## Login

The dashboard is password protected. Default login: **username `admin`  /  password `civil`**
(click **Logout** in the header to sign out; 5 wrong attempts lock the login for 30 seconds).

To change the credentials, set environment variables before starting, e.g. in PowerShell:

```powershell
$env:CAREPULSE_USER="nurse1"; $env:CAREPULSE_PASSWORD="MyNewPassword"; py -3 run.py
```

## Using the dashboard

| Control | What it does |
|---|---|
| Input | Switch between webcam and simulation |
| Settings | Patient details, inactivity threshold (5-60 s), motion sensitivity, camera angle, webcam #0/#1/simulation |
| Nurse Call | Logs a nurse-call event |
| Acknowledge & Silence | Silences an active alarm (re-arms when motion resumes) |
| Snapshot | Saves & downloads the current annotated frame (`output/snapshots/`) |
| Download buttons | `activity_log.csv`, `frame_log.csv`, `summary.json`, and a shareable project zip |

Tips for real webcam use: sit so your head and shoulders are visible; use good lighting; if the camera is
mounted on the ceiling choose **Overhead** in Settings. Lower the motion sensitivity number to detect subtler movement.

## What the engine does

- **Posture** from 17 body keypoints (spine angle, head/shoulder geometry, bounding box), smoothed over a few frames.
- **Motion / inactivity** from frame differencing; a median filter stops single noisy frames from resetting the timer.
- **Alarm** when no motion lasts longer than the threshold; **fall alert** on a fast upright -> lying change with a burst of motion.
- **Events** (staff checkup = 2+ people, food/drink item near the patient, sleep phase) are debounced so they are
  logged once with their real start/end/duration.
- Every launch starts a fresh log; the previous session is moved to `output/archive/`.

## Files

```
run.py                one-click bootstrap (venv + install + start)
app.py                Flask server, MJPEG stream, REST API
monitor_core.py       detection / posture / alarm / logging engine
desktop_monitor.py    OpenCV desktop window
start_*.bat/.command/.sh   launchers
yolov8n.pt, yolov8n-pose.pt   bundled model weights (no download needed)
templates/ static/    dashboard (fonts, icons and Chart.js are bundled - works offline)
CarePulse_Offline_Preview.html   standalone phone/desktop demo, no install needed
output/               logs, snapshots, archive of old sessions
```

## Smoothness & stability (v2.5)

- Live video runs at camera speed (up to 30 fps); the AI analysis runs in parallel, so a slow PC never makes the picture freeze.
- Served by *waitress* (a robust production server) instead of Flask's test server.
- The dashboard times out slow requests, shows **RECONNECTING...** if the server is unreachable, and automatically restarts
  the video stream if it stalls, drops, or the browser tab was in the background.
- If the webcam stops delivering frames it is reopened automatically, then falls back to simulation with a message.

## GPU acceleration

If an **NVIDIA** graphics card is detected, the launcher installs the GPU build of PyTorch once (large download) and the AI then runs
on the GPU with full-size inference. The header shows **AI GPU / AI CPU** with the analysis speed. Apple-silicon Macs use the Apple GPU
automatically. No GPU or a failed GPU start falls back to the CPU. To retry GPU setup, delete the `.venv` folder and launch again
(update your NVIDIA driver first if it fails).

## Troubleshooting

- **Camera shows low fps** - the app now requests the camera's MJPG mode; also improve room lighting (cameras slow down in dim light).

- **Analysis feels slow** - the status panel updates at the AI speed (shown as analysis fps in `/api/status`); closing other heavy apps helps.

- **"Python was not found"** - install Python and tick *Add to PATH*, then run the launcher again.
- **Webcam not detected / busy** - close other apps using the camera, then Settings -> Webcam #1 or #0.
  If it cannot be opened the app falls back to Simulation and shows a message.
- **Port 5000 busy** (e.g. macOS AirPlay) - the app automatically picks the next free port and prints the URL.
- **No alarm sound** - browsers allow sound only after a click on the page; click anywhere once.
- **Reinstall packages** - delete the `.venv` folder and run the launcher again.
