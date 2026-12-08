#!/usr/bin/env bash
# CarePulse AI launcher for macOS / Linux
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then PY=python3; elif command -v python >/dev/null 2>&1; then PY=python; else
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and try again."; read -r -p "Press Enter..." _; exit 1; fi
$PY run.py desktop "$@"
