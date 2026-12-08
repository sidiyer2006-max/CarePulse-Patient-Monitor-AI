"""
CarePulse AI - Standalone desktop monitor (OpenCV window).
Keys: Q/ESC quit | A acknowledge alarm | D toggle webcam/simulation | S snapshot | K toggle skeleton
"""

from pathlib import Path

import cv2

from monitor_core import PatientMonitorEngine


def main():
    engine = PatientMonitorEngine(base_dir=Path(__file__).resolve().parent)

    print("\n" + "=" * 65)
    print("   CAREPULSE AI - PATIENT MONITOR (DESKTOP MODE)")
    print("=" * 65)
    engine.open_camera()

    window = "CarePulse AI - Patient Activity & Posture Monitor"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 900, 680)

    print("[KEYS] Q/ESC quit | A acknowledge | D webcam<->simulation | S snapshot | K skeleton")
    try:
        while True:
            frame = engine.step()
            if frame is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            cv2.imshow(window, frame)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("a"), ord("A")):
                engine.acknowledge_alarm()
                print("[INFO] Alarm acknowledged.")
            elif key in (ord("d"), ord("D")):
                if engine.is_demo_mode:
                    ok, msg = engine.switch_source("camera", 0)
                else:
                    ok, msg = engine.switch_source("demo")
                print(f"[INFO] {msg}")
            elif key in (ord("s"), ord("S")):
                name, _ = engine.capture_snapshot()
                print(f"[INFO] Snapshot saved: {name}")
            elif key in (ord("k"), ord("K")):
                engine.show_skeleton = not engine.show_skeleton
                print(f"[INFO] Skeleton overlay: {'ON' if engine.show_skeleton else 'OFF'}")
    finally:
        engine.stop()
        cv2.destroyAllWindows()
        print("\nSession ended. Shift aggregates:")
        for k, v in engine.summary.items():
            print(f"  - {k}: {v}")
        print(f"Logs saved in: {engine.output_dir}")


if __name__ == "__main__":
    main()
