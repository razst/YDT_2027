"""
Color calibration tool.

Usage:
  - LEFT-CLICK on the ball's body (NOT on the bright reflection) to sample its color.
  - The HSV values and ranges are saved to calibrated_hsv.json
    (and appended to calibrated_hsv.txt as a log).
  - q : quit
"""

import json
import time
import cv2
import numpy as np

CALIB_FILE = "calibrated_hsv.json"
LOG_FILE = "calibrated_hsv.txt"

SPEC_V_MIN = 230         # highlight: brightness above this...
SPEC_S_MAX = 70          # ...and saturation below this
SPEC_MAX_AREA = 2500     # bigger bright regions are background, not highlights

state = {"click": None, "last": None}


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["click"] = (x, y)


def make_ranges(h, s, v, hue_tol=12):
    """Build HSV ranges around a sampled color, wide on S and V for reflections."""
    h, s, v = int(h), int(s), int(v)
    s_lo = max(25, s - 100)
    v_lo = max(30, v - 120)
    lo, hi = h - hue_tol, h + hue_tol
    if lo < 0:  # hue wraps (reds)
        return [((0, s_lo, v_lo), (hi, 255, 255)), ((180 + lo, s_lo, v_lo), (179, 255, 255))]
    if hi > 179:
        return [((lo, s_lo, v_lo), (179, 255, 255)), ((0, s_lo, v_lo), (hi - 180, 255, 255))]
    return [((lo, s_lo, v_lo), (hi, 255, 255))]


def remove_specular(frame):
    """Inpaint small bright/low-saturation highlights so they don't skew the sampled color."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    spec = ((hsv[..., 2] > SPEC_V_MIN) & (hsv[..., 1] < SPEC_S_MAX)).astype(np.uint8) * 255

    n, labels, stats, _ = cv2.connectedComponentsWithStats(spec, connectivity=8)
    small = np.zeros_like(spec)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= SPEC_MAX_AREA:
            small[labels == i] = 255

    small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)
    return cv2.inpaint(frame, small, 5, cv2.INPAINT_TELEA)


def save_calibration(h, s, v, ranges):
    data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hsv": [int(h), int(s), int(v)],
        "ranges": [[list(lo), list(hi)] for lo, hi in ranges],
    }
    try:
        with open(CALIB_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{data['timestamp']}] HSV: H={int(h)}, S={int(s)}, V={int(v)} | Ranges: {ranges}\n")
        print(f"Saved calibration to {CALIB_FILE}")
    except Exception as e:
        print(f"Error saving to file: {e}")


def main():
    cap = cv2.VideoCapture(0)  # change index if you have multiple cameras
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    cv2.namedWindow("Calibrate")
    cv2.setMouseCallback("Calibrate", on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        if state["click"]:
            cx, cy = state["click"]
            state["click"] = None
            clean = remove_specular(frame)
            hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
            patch = hsv[max(0, cy - 5):cy + 6, max(0, cx - 5):cx + 6].reshape(-1, 3)
            h, s, v = np.median(patch, axis=0)
            ranges = make_ranges(h, s, v)
            print(f"Calibrated to HSV ~ ({int(h)}, {int(s)}, {int(v)})")
            save_calibration(h, s, v, ranges)
            state["last"] = (cx, cy, int(h), int(s), int(v))

        if state["last"]:
            cx, cy, h, s, v = state["last"]
            cv2.circle(frame, (cx, cy), 8, (0, 255, 0), 2)
            cv2.putText(frame, f"Saved HSV=({h},{s},{v})", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.putText(frame, "Click on the ball body to calibrate | q = quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Calibrate", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()