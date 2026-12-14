"""
Ball detection by a fixed HSV range (tolerates shiny / reflective balls).

The HSV ranges are loaded from calibrated_hsv.json, created by calibrate_color.py.
If the file is missing, a default orange range is used.

Usage:
  - q : quit
"""

import json
import os
import time
import cv2
import numpy as np

CALIB_FILE = "calibrated_hsv.json"
DEFAULT_RANGES = [((5, 100, 60), (20, 255, 255))]  # orange

MIN_RADIUS = 10          # ignore blobs smaller than this (pixels)
MIN_FILL = 0.70          # hull area / enclosing-circle area (1.0 = perfect circle)
MIN_SOLIDITY = 0.60      # blob area / hull area (rejects stringy shapes)
MAX_BALLS = 10
HOLD_FRAMES = 8          # keep a lost ball this many frames (covers flicker)

SPEC_V_MIN = 230
SPEC_S_MAX = 70
SPEC_MAX_AREA = 2500


def load_ranges():
    if not os.path.exists(CALIB_FILE):
        print(f"{CALIB_FILE} not found - using default orange range")
        return DEFAULT_RANGES
    with open(CALIB_FILE, encoding="utf-8") as f:
        data = json.load(f)
    ranges = [(tuple(lo), tuple(hi)) for lo, hi in data["ranges"]]
    print(f"Loaded HSV {data['hsv']} from {CALIB_FILE}")
    return ranges


def remove_specular(frame):
    """Inpaint small bright/low-saturation highlights so they don't break the ball's mask."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    spec = ((hsv[..., 2] > SPEC_V_MIN) & (hsv[..., 1] < SPEC_S_MAX)).astype(np.uint8) * 255

    n, labels, stats, _ = cv2.connectedComponentsWithStats(spec, connectivity=8)
    small = np.zeros_like(spec)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= SPEC_MAX_AREA:
            small[labels == i] = 255

    small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)
    return cv2.inpaint(frame, small, 5, cv2.INPAINT_TELEA)


def candidates_from_mask(mask):
    """Turn a binary mask into (x, y, r) ball candidates using hull-based shape checks."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area < 1:
            continue
        (x, y), r = cv2.minEnclosingCircle(hull)
        if r < MIN_RADIUS:
            continue
        fill = hull_area / (np.pi * r * r)
        solidity = cv2.contourArea(c) / hull_area
        if fill >= MIN_FILL and solidity >= MIN_SOLIDITY:
            found.append((hull_area, (int(x), int(y), int(r))))
    found.sort(reverse=True)
    return [f[1] for f in found[:MAX_BALLS]]


def detect_by_color(clean, ranges):
    blurred = cv2.GaussianBlur(clean, (9, 9), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # large close fills the holes left by reflections
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return candidates_from_mask(mask), mask


def update_tracks(tracks, detections):
    """Keep balls alive for a few frames when a reflection makes them flicker out."""
    new = [[x, y, r, 0] for (x, y, r) in detections]
    for x, y, r, age in tracks:
        matched = any(np.hypot(x - d[0], y - d[1]) < max(r, d[2]) * 1.5 for d in detections)
        if not matched and age < HOLD_FRAMES:
            new.append([x, y, r, age + 1])
    return new


def main():
    ranges = load_ranges()

    cap = cv2.VideoCapture(0)  # change index if you have multiple cameras
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    tracks = []
    fps = 0.0
    prev_time = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        now = time.perf_counter()
        inst_fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps = inst_fps if fps == 0.0 else 0.9 * fps + 0.1 * inst_fps

        clean = remove_specular(frame)
        detections, mask = detect_by_color(clean, ranges)
        tracks = update_tracks(tracks, detections)

        for x, y, r, age in tracks:
            color = (0, 255, 0) if age == 0 else (0, 220, 255)  # yellow = held through flicker
            cv2.circle(frame, (x, y), r, color, 2)
            cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(frame, f"({x},{y}) r={r}", (x - r, y - r - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.putText(frame, f"balls: {len(tracks)} | q = quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Ball Detector", frame)
        cv2.imshow("Mask", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()