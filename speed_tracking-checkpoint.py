import time
import math
from pathlib import Path
import cv2
from ultralytics import YOLO
import numpy as np
import json
from datetime import datetime

# -------- CONFIG --------
PROJECT_DIR = Path.cwd()
VIDEO_PATH = PROJECT_DIR / "vedios" / "traffic.mp4"
MODEL_LOCAL = PROJECT_DIR / "models" / "best.pt"   # if you trained your own
METER_PER_PIXEL = None   # None = calibration, or set fixed value (e.g. 0.05)
SPEED_THRESHOLDS = {     # km/h thresholds
    "car": 60,
    "truck": 50,
    "bus": 50,
    "motorbike": 45,
    "bicycle": 25
}
# ------------------------

def load_model():
    if MODEL_LOCAL.exists():
        print("Loading local model:", MODEL_LOCAL)
        return YOLO(str(MODEL_LOCAL))
    else:
        print("Local model not found. Using yolov8n (auto-download).")
        return YOLO("yolov8n.pt")

def calibrate_meter_per_pixel(cap):
    print("\n--- Calibration mode ---")
    print("Click TWO points on a known distance (e.g. lane width), then press 'c' to confirm.")
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read frame for calibration.")
    pts = []

    def mouse_cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            cv2.circle(frame_vis, (x, y), 5, (0, 0, 255), -1)

    frame_vis = frame.copy()
    cv2.namedWindow("Calibration - click 2 points")
    cv2.setMouseCallback("Calibration - click 2 points", mouse_cb)

    while True:
        vis = frame_vis.copy()
        if len(pts) >= 2:
            cv2.line(vis, pts[0], pts[1], (0,255,0), 2)
        cv2.imshow("Calibration - click 2 points", vis)
        k = cv2.waitKey(1) & 0xFF
        if len(pts) >= 2 and k == ord('c'):
            break
        if k == ord('q'):
            break

    cv2.destroyWindow("Calibration - click 2 points")
    if len(pts) < 2:
        print("Calibration aborted. Using default.")
        return None
    p1, p2 = pts[0], pts[1]
    pix_dist = math.hypot(p2[0]-p1[0], p2[1]-p1[1])
    print(f"Pixel distance: {pix_dist:.2f} px")
    real = input("Enter real-world distance in meters (e.g. 3.5): ")
    try:
        real = float(real)
        mpp = real / pix_dist
        print(f"Calibration done: 1 px = {mpp:.6f} m")
        return mpp
    except:
        print("Invalid input. Calibration failed.")
        return None

def safe_get(arr, i):
    try:
        return arr[i]
    except:
        return None

def main():
    if not VIDEO_PATH.exists():
        print("Error: video not found at:", VIDEO_PATH)
        return

    model = load_model()
    names = getattr(model, "names", None) or {}

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video opened: {VIDEO_PATH} | {width}x{height} @ {fps} FPS")

    # Calibration
    global METER_PER_PIXEL
    if METER_PER_PIXEL is None:
        print("METER_PER_PIXEL not set. Starting calibration...")
        mpp = calibrate_meter_per_pixel(cap)
        if mpp is None:
            METER_PER_PIXEL = 0.05
        else:
            METER_PER_PIXEL = mpp
    print("Using meters_per_pixel =", METER_PER_PIXEL)

    # Prepare video writer
    out_path = PROJECT_DIR / "output_with_speed.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    # Tracking / state
    prev_pos = {}       # id -> (frame_idx, cx, cy)
    speeds = {}         # id -> last computed speed_kmh
    overspeed_set = set()
    counts = {}         # class_name -> count of unique IDs
    counted_ids = set()
    frame_idx = 0
    log_data = []       # <-- structured log

    print("Processing... Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        results = model.track(frame, persist=True)
        res = results[0]

        boxes = getattr(res, "boxes", None)
        annotated = frame.copy()

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            ids_arr = None
            try:
                if boxes.id is not None:
                    ids_arr = boxes.id.cpu().numpy()
            except:
                ids_arr = None

            for i, box in enumerate(xyxy):
                x1, y1, x2, y2 = map(int, box[:4])
                cls_i = int(safe_get(cls_arr, i)) if cls_arr is not None else -1
                id_i = int(safe_get(ids_arr, i)) if ids_arr is not None else None
                label = names.get(cls_i, str(cls_i)).lower() if names else str(cls_i)

                # 🚫 Skip persons completely
                if label == "person":
                    continue

                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                # Count unique vehicles
                if id_i is not None and id_i not in counted_ids:
                    counts[label] = counts.get(label, 0) + 1
                    counted_ids.add(id_i)

                # Speed estimation
                speed_kmh = None
                if id_i is not None and id_i in prev_pos:
                    prev_frame, px, py = prev_pos[id_i]
                    dt = (frame_idx - prev_frame) / fps
                    if dt > 0:
                        pixel_dist = math.hypot(cx - px, cy - py)
                        meters = pixel_dist * METER_PER_PIXEL
                        speed_m_s = meters / dt
                        speed_kmh = speed_m_s * 3.6
                        speeds[id_i] = speed_kmh
                if id_i is not None:
                    prev_pos[id_i] = (frame_idx, cx, cy)

                # Overspeed check
                overspeed = False
                thresh = SPEED_THRESHOLDS.get(label, None)
                if speed_kmh is not None and thresh is not None and speed_kmh > thresh:
                    overspeed = True
                    if id_i not in overspeed_set:
                        print(f"ALERT: ID {id_i} | {label} | {speed_kmh:.1f} km/h -> OVERSPEED")
                        overspeed_set.add(id_i)

                # Draw overlay
                color = (0, 0, 255) if overspeed else (0, 255, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                id_text = f"ID:{id_i}" if id_i is not None else ""
                speed_text = f"{int(speed_kmh)} km/h" if speed_kmh is not None else "-"
                text = f"{label} {id_text} {speed_text}"
                cv2.putText(annotated, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Info panel
        y0 = 30
        cv2.putText(annotated, f"Frame: {frame_idx}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(annotated, f"Counts: {counts}", (10, y0+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(annotated, f"Active tracks: {len(prev_pos)}", (10, y0+45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # ---- Frame log entry ----
        frame_log = {
            "timestamp": datetime.utcnow().isoformat(),
            "frame": frame_idx,
            "vehicle_count": sum(counts.values()),
            "counts_per_class": counts.copy(),
            "overspeed_alerts": []
        }
        for vid, spd in speeds.items():
            for cls, thresh in SPEED_THRESHOLDS.items():
                if spd > thresh:
                    frame_log["overspeed_alerts"].append({
                        "id": vid,
                        "type": cls,
                        "speed_kmph": round(spd, 1),
                        "limit": thresh
                    })
        log_data.append(frame_log)

        # Show & save frame
        cv2.imshow("Speed Tracking", annotated)
        out.write(annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            cv2.waitKey(0)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Save JSON log
    log_path = PROJECT_DIR / "traffic_log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=4)
    print("Saved output video to:", out_path)
    print("Saved JSON log to:", log_path)

if __name__ == "__main__":
    main()