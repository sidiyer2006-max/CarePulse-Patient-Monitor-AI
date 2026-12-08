"""
CarePulse AI one-click launcher (Windows / macOS / Linux).
Creates a private virtual environment on first run, installs the requirements, then starts the app.

    python run.py            -> web dashboard (opens your browser)
    python run.py desktop    -> OpenCV desktop window
    python run.py web --lan  -> web dashboard reachable from other devices on your network
"""

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQ = ROOT / "requirements.txt"
MARKER = VENV / ".deps_installed"
GPU_MARKER = VENV / ".gpu_checked"
CUDA_INDEXES = ["cu126", "cu124", "cu121"]   # newest first; the first that works is used


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def pause_and_exit(code):
    if os.name == "nt":
        input("\nPress Enter to close...")
    sys.exit(code)


def ensure_environment():
    if sys.version_info < (3, 8):
        print("[ERROR] Python 3.8 or newer is required. Please install it from https://www.python.org/downloads/")
        pause_and_exit(1)

    py = venv_python()
    if not py.exists():
        print("[SETUP] Creating private Python environment (first run only)...")
        try:
            venv.create(VENV, with_pip=True)
        except Exception as exc:
            print(f"[WARN] Could not create a virtual environment ({exc}).")
            print("       Falling back to installing into your current Python.")
            return Path(sys.executable), False

    needs_install = (not MARKER.exists()) or MARKER.stat().st_mtime < REQ.stat().st_mtime
    return py, needs_install


def install(py):
    print("[SETUP] Installing dependencies - this can take several minutes the first time (internet needed once)...")
    cmds = [
        [str(py), "-m", "pip", "install", "--upgrade", "pip"],
        [str(py), "-m", "pip", "install", "-r", str(REQ)],
    ]
    for cmd in cmds:
        code = subprocess.call(cmd)
        if code != 0 and "-r" in cmd:
            print("\n[ERROR] Dependency installation failed. Check your internet connection and run this again.")
            pause_and_exit(code)
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text("ok")
    print("[SETUP] Dependencies installed.\n")


def has_nvidia_gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.call([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20) == 0
    except Exception:
        return False


def torch_has_cuda(py):
    code = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.call([str(py), "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def ensure_gpu(py):
    """If an NVIDIA GPU is present, make sure PyTorch is the CUDA build (the default pip build is CPU-only)."""
    if sys.platform == "darwin" or GPU_MARKER.exists() or not has_nvidia_gpu():
        return
    print("[GPU] NVIDIA graphics card detected - checking GPU acceleration...")
    if torch_has_cuda(py):
        print("[GPU] GPU acceleration is already available.\n")
        GPU_MARKER.write_text("ok")
        return
    print("[GPU] Installing the GPU-enabled PyTorch (large download, several minutes, only once)...")
    for tag in CUDA_INDEXES:
        code = subprocess.call([str(py), "-m", "pip", "install", "--upgrade", "torch", "torchvision",
                                "--index-url", f"https://download.pytorch.org/whl/{tag}"])
        if code == 0 and torch_has_cuda(py):
            print(f"[GPU] GPU acceleration enabled ({tag}).\n")
            GPU_MARKER.write_text(tag)
            return
        print(f"[GPU] The {tag} build did not work, trying the next one...")
    print("[GPU] Could not enable the GPU (update your NVIDIA driver, then delete the .venv folder to retry).")
    print("      The app will run on the CPU instead.\n")
    GPU_MARKER.write_text("failed")


def main():
    args = sys.argv[1:]
    mode = "web"
    if args and args[0] in ("web", "desktop"):
        mode = args.pop(0)
    script = "desktop_monitor.py" if mode == "desktop" else "app.py"

    py, needs_install = ensure_environment()
    ensure_gpu(py)
    if needs_install:
        install(py)

    os.chdir(ROOT)
    try:
        code = subprocess.call([str(py), script] + args)
    except KeyboardInterrupt:
        code = 0
    if code not in (0, None):
        print(f"\n[ERROR] The monitor stopped with exit code {code}.")
        pause_and_exit(code)


if __name__ == "__main__":
    main()
