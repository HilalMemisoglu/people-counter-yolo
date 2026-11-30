"""
People counting with YOLO + ByteTrack.

Counts people crossing a horizontal line (in / out), the number of unique
people seen, and the instant crowd level. Writes an annotated video, a
per-frame CSV log and, optionally, a short GIF for demos.

Usage:
    python people_counter.py --source video.mp4
    python people_counter.py --source video.mp4 --line 0.8 --direction up --exit-left 0.1 --exit-right 0.9 --blur --gif demo.gif --gif-start 28 --gif-seconds 7
"""
import argparse
import csv
from collections import defaultdict

import cv2
from PIL import Image
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Count people crossing a line in a video.")
    p.add_argument("--source", default="images/people.mp4", help="input video")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO weights")
    p.add_argument("--output", default="output.mp4", help="annotated output video")
    p.add_argument("--csv", default="counts.csv", help="per-frame log")
    p.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--classes", type=int, nargs="*", default=[0],
                   help="class ids to keep (COCO 0 = person); pass nothing for all classes")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    p.add_argument("--device", default=None, help="e.g. 0 or cpu")
    p.add_argument("--line", type=float, default=0.8, help="counting line position (0 = top, 1 = bottom)")
    p.add_argument("--direction", choices=["down", "up"], default="up",
                   help="movement direction across the horizontal line that counts as IN")
    p.add_argument("--exit-left", type=float, default=0.1,
                   help="vertical exit line near the left side (0 = left edge); crossing it to the left counts as OUT. "
                        "Negative value disables it")
    p.add_argument("--exit-right", type=float, default=0.9,
                   help="vertical exit line near the right side (1 = right edge); crossing it to the right counts as OUT. "
                        "Negative value disables it")
    p.add_argument("--anchor", choices=["bottom", "center"], default="bottom",
                   help="point of the box that must cross the line (bottom = feet)")
    p.add_argument("--min-frames", type=int, default=3,
                   help="a track must be seen this many frames before it is counted")
    p.add_argument("--area", type=float, default=None,
                   help="real scene area in m2; if given, density is shown as people/m2")
    p.add_argument("--levels", type=int, nargs=2, default=(5, 15),
                   help="LOW/MEDIUM/HIGH thresholds when --area is not given")
    p.add_argument("--blur", action="store_true", help="blur the head region of every person")
    p.add_argument("--gif", default=None, help="also save a short GIF demo to this path")
    p.add_argument("--gif-start", type=float, default=0, help="GIF start time in seconds")
    p.add_argument("--gif-seconds", type=float, default=8, help="GIF length in seconds")
    p.add_argument("--gif-width", type=int, default=640, help="GIF width in pixels")
    return p.parse_args()


def crowd_level(n, area, levels):
    """Instant crowd density as people/m2, or a LOW / MEDIUM / HIGH label."""
    if area:
        return f"{n / area:.2f} people/m2"
    low, high = levels
    if n < low:
        return "LOW"
    if n <= high:
        return "MEDIUM"
    return "HIGH"


def draw_panel(frame, lines):
    """Semi-transparent info panel in the top-left corner."""
    h = 30 * len(lines) + 15
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (400, 10 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (20, 40 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def blur_head(frame, x1, y1, x2, y2):
    """Blur the top part of a person box, where the head is."""
    H, W = frame.shape[:2]
    x1, x2 = max(0, x1), min(W, x2)
    y1 = max(0, y1)
    y2 = min(H, y1 + max(1, (y2 - y1) // 4))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = frame[y1:y2, x1:x2]
    k = max(15, ((x2 - x1) // 2) | 1)          # odd kernel size, scaled to box width
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def main():
    a = parse_args()
    model = YOLO(a.model)

    cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    line_y = int(h * a.line)
    exit_l = int(w * a.exit_left) if a.exit_left >= 0 else None
    exit_r = int(w * a.exit_right) if a.exit_right >= 0 else None

    seen = defaultdict(int)        # frames each track id has been seen
    last_y = {}                    # anchor y of each id in its previous frame
    last_x = {}                    # anchor x of each id in its previous frame
    unique = set()                 # confirmed ids (seen >= min_frames)
    entered, exited = set(), set()

    gif_frames, gif_step = [], max(1, round(fps / 10))   # ~10 fps GIF
    gif_min = int(a.gif_start * fps)
    gif_max = int((a.gif_start + a.gif_seconds) * fps)

    results = model.track(source=a.source, stream=True, persist=True,
                          conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                          classes=a.classes or None, tracker=a.tracker,
                          device=a.device, verbose=False)

    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["frame", "second", "people_now", "unique_people", "in", "out", "inside", "crowd_level"])

        for frame_no, r in enumerate(results):
            frame = r.orig_img.copy()
            boxes = r.boxes
            people_now = len(boxes)

            if boxes.id is not None:
                for tid, (x1, y1, x2, y2), c in zip(boxes.id.int().tolist(),
                                                     boxes.xyxy.int().tolist(),
                                                     boxes.conf.tolist()):
                    ax = (x1 + x2) // 2
                    ay = y2 if a.anchor == "bottom" else (y1 + y2) // 2

                    seen[tid] += 1
                    confirmed = seen[tid] >= a.min_frames
                    if confirmed:
                        unique.add(tid)

                    # Horizontal line: one direction is IN, the other is OUT
                    prev = last_y.get(tid)
                    if confirmed and prev is not None:
                        down = prev < line_y <= ay
                        up = prev >= line_y > ay
                        went_in = down if a.direction == "down" else up
                        went_out = up if a.direction == "down" else down
                        if went_in:
                            entered.add(tid)
                        elif went_out:
                            exited.add(tid)
                    last_y[tid] = ay

                    # Vertical exit lines (side doors)
                    prev_x = last_x.get(tid)
                    if confirmed and prev_x is not None:
                        if exit_r is not None and prev_x < exit_r <= ax:
                            exited.add(tid)
                        if exit_l is not None and prev_x > exit_l >= ax:
                            exited.add(tid)
                    last_x[tid] = ax

                    if a.blur:
                        blur_head(frame, x1, y1, x2, y2)
                    color = (0, 200, 0) if confirmed else (0, 200, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, (ax, ay), 4, (0, 0, 255), -1)
                    cv2.putText(frame, f"ID {tid} {c:.2f}", (x1, max(y1 - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            level = crowd_level(people_now, a.area, a.levels)
            inside = max(0, len(entered) - len(exited))
            cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 255), 2)
            for ex in (exit_l, exit_r):
                if ex is not None:
                    cv2.line(frame, (ex, 0), (ex, h), (255, 200, 0), 2)
            draw_panel(frame, [
                f"People now: {people_now}",
                f"Unique people: {len(unique)}",
                f"In: {len(entered)}   Out: {len(exited)}   Inside: {inside}",
                f"Crowd level: {level}",
            ])

            writer.write(frame)
            log.writerow([frame_no, round(frame_no / fps, 2), people_now, len(unique),
                          len(entered), len(exited), inside, level])

            if a.gif and gif_min <= frame_no < gif_max and frame_no % gif_step == 0:
                small = cv2.resize(frame, (a.gif_width, int(h * a.gif_width / w)))
                gif_frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

    writer.release()

    if a.gif and gif_frames:
        gif_frames[0].save(a.gif, save_all=True, append_images=gif_frames[1:],
                           duration=int(1000 * gif_step / fps), loop=0, optimize=True)

    print("=== RESULT ===")
    print(f"Unique people : {len(unique)}")
    print(f"In / Out      : {len(entered)} / {len(exited)}")
    print(f"Still inside  : {max(0, len(entered) - len(exited))}")
    print(f"Video -> {a.output}   Log -> {a.csv}" + (f"   GIF -> {a.gif}" if a.gif else ""))


if __name__ == "__main__":
    main()
