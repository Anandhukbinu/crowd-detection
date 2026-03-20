"""
=============================================================
 Real-Time Crowd Detection & Overcrowding Alert System
 Author  : <Your Name>
 Model   : YOLOv8 (Ultralytics)
 Version : 1.0.0
=============================================================
"""

import cv2
import numpy as np
import imutils
import threading
import time
import argparse
import os
from datetime import datetime
from ultralytics import YOLO

# ─────────────────────────── CLI Arguments ──────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Crowd Detection using YOLOv8")
    parser.add_argument("--source",    type=str,   default=None,
                        help="Video source: 0 = webcam, RTSP URL, HTTP URL, or video file path")
    parser.add_argument("--threshold", type=int,   default=5,
                        help="Number of nearby people to trigger overcrowding alert (default: 5)")
    parser.add_argument("--distance",  type=int,   default=75,
                        help="Pixel distance to consider people 'close' (default: 75)")
    parser.add_argument("--conf",      type=float, default=0.4,
                        help="Detection confidence threshold (default: 0.4)")
    parser.add_argument("--output",    type=str,   default="output.avi",
                        help="Output video file path (default: output.avi)")
    parser.add_argument("--no-save",   action="store_true",
                        help="Disable saving output video")
    parser.add_argument("--no-show",   action="store_true",
                        help="Disable live display window")
    parser.add_argument("--model",     type=str,   default="yolov8n.pt",
                        help="YOLOv8 model variant (default: yolov8n.pt)")
    return parser.parse_args()

# ─────────────────────────── Configuration ──────────────────────────────────

PHONE_CAM_URL = "http://<PHONE_IP>:8080/video"   # IP Webcam (Android)
CCTV_RTSP_URL = "rtsp://<USER>:<PASS>@<IP>:<PORT>/stream"

# ─────────────────────────── Helper: Frame Reader ───────────────────────────

class VideoStream:
    """Threaded frame reader to prevent buffer lag on RTSP/HTTP streams."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise IOError(f"[ERROR] Cannot open video source: {source}")
        self.frame  = None
        self.lock   = threading.Lock()
        self.running = True
        self.thread  = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        # Wait for first frame
        print("[INFO] Waiting for first frame...")
        for _ in range(50):
            if self.frame is not None:
                break
            time.sleep(0.1)

    def _update(self):
        while self.running:
            grabbed, frame = self.cap.read()
            if grabbed:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def release(self):
        self.running = False
        self.cap.release()

# ─────────────────────────── Helper: Draw Utilities ─────────────────────────

def draw_label(frame, text, pos, font_scale=0.6, thickness=2,
               bg_color=(0, 0, 0), text_color=(255, 255, 255)):
    """Draw a filled-background label on the frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x, y - h - baseline - 4), (x + w + 4, y + baseline), bg_color, -1)
    cv2.putText(frame, text, (x + 2, y - 2), font, font_scale, text_color, thickness)

def draw_hud(frame, total_people, overcrowded_count, fps, alert_active):
    """Draw HUD overlay with statistics."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Top-left stats panel
    cv2.rectangle(overlay, (0, 0), (260, 110), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, "CROWD MONITOR",  (10, 22),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(frame, f"People : {total_people}",       (10, 48),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"Crowded: {overcrowded_count}",  (10, 72),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255) if alert_active else (255, 255, 255), 1)
    cv2.putText(frame, f"FPS    : {fps:.1f}",            (10, 96),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)

    # Alert banner
    if alert_active:
        banner_overlay = frame.copy()
        cv2.rectangle(banner_overlay, (0, h - 50), (w, h), (0, 0, 180), -1)
        cv2.addWeighted(banner_overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"⚠  OVERCROWDING DETECTED  ({overcrowded_count} people in dense zone)",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Timestamp (bottom-right)
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    (tw, _), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(frame, ts, (w - tw - 8, h - 8 if not alert_active else h - 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

# ─────────────────────────── Core Detection Loop ────────────────────────────

def detect_overcrowding(source, conf_thresh, crowd_threshold, proximity_dist,
                         output_path, save_video, show_window, model_name):

    print(f"[INFO] Loading model: {model_name}")
    model = YOLO(model_name)

    print(f"[INFO] Opening video source: {source}")
    vs = VideoStream(source)

    writer  = None
    fps_tracker = []
    frame_count = 0

    print("[INFO] Starting detection loop  (press 'q' to quit) ...")

    while True:
        t_start = time.time()
        frame = vs.read()
        if frame is None:
            continue

        frame = imutils.resize(frame, width=900)
        H, W = frame.shape[:2]

        # ── YOLOv8 inference ──────────────────────────────────────────────
        results    = model(frame, conf=conf_thresh, verbose=False)[0]
        boxes      = results.boxes.xyxy.cpu().numpy()
        class_ids  = results.boxes.cls.cpu().numpy()

        # Keep only 'person' (class 0)
        person_indices = [i for i, cid in enumerate(class_ids) if int(cid) == 0]
        person_boxes   = boxes[person_indices]
        person_centroids = [
            (int((x1 + x2) / 2), int((y1 + y2) / 2))
            for x1, y1, x2, y2 in person_boxes
        ]

        # ── Overcrowding detection ────────────────────────────────────────
        overcrowded = set()
        n = len(person_centroids)
        if n >= crowd_threshold:
            for i in range(n):
                close_count = 0
                for j in range(n):
                    if i != j:
                        dist = np.linalg.norm(
                            np.array(person_centroids[i]) - np.array(person_centroids[j])
                        )
                        if dist < proximity_dist:
                            close_count += 1
                if close_count >= (crowd_threshold - 1):
                    overcrowded.add(i)
                    for j in range(n):
                        if j != i:
                            dist = np.linalg.norm(
                                np.array(person_centroids[i]) - np.array(person_centroids[j])
                            )
                            if dist < proximity_dist:
                                overcrowded.add(j)

        # ── Draw detections ───────────────────────────────────────────────
        for idx, (x1, y1, x2, y2) in enumerate(person_boxes):
            is_crowded = idx in overcrowded
            box_color  = (0, 0, 230) if is_crowded else (0, 210, 90)
            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), box_color, 2)
            cv2.circle(frame, person_centroids[idx], 4, box_color, -1)
            if is_crowded:
                draw_label(frame, "CROWDED", (x1i, y1i), bg_color=(0, 0, 180))

        # ── Draw connecting lines between crowded people ──────────────────
        crowded_list = list(overcrowded)
        for i in range(len(crowded_list)):
            for j in range(i + 1, len(crowded_list)):
                c1 = person_centroids[crowded_list[i]]
                c2 = person_centroids[crowded_list[j]]
                dist = np.linalg.norm(np.array(c1) - np.array(c2))
                if dist < proximity_dist:
                    cv2.line(frame, c1, c2, (0, 0, 200), 1, cv2.LINE_AA)

        # ── FPS tracking ──────────────────────────────────────────────────
        fps_tracker.append(1.0 / max(time.time() - t_start, 1e-6))
        if len(fps_tracker) > 30:
            fps_tracker.pop(0)
        fps = np.mean(fps_tracker)

        # ── HUD ───────────────────────────────────────────────────────────
        draw_hud(frame, n, len(overcrowded), fps, alert_active=bool(overcrowded))

        # ── Write output ──────────────────────────────────────────────────
        if save_video:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(output_path, fourcc, 20, (W, H), True)
            writer.write(frame)

        # ── Display ───────────────────────────────────────────────────────
        if show_window:
            cv2.imshow("Crowd Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] 'q' pressed — exiting.")
                break

        frame_count += 1

    # ── Cleanup ───────────────────────────────────────────────────────────
    vs.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. Processed {frame_count} frames.")
    if save_video:
        print(f"[INFO] Output saved → {output_path}")

# ─────────────────────────── Entry Point ────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # Resolve source
    if args.source is None:
        print("[INFO] No --source given. Defaulting to webcam (0).")
        source = 0
    elif args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source

    detect_overcrowding(
        source          = source,
        conf_thresh     = args.conf,
        crowd_threshold = args.threshold,
        proximity_dist  = args.distance,
        output_path     = args.output,
        save_video      = not args.no_save,
        show_window     = not args.no_show,
        model_name      = args.model,
    )
