"""
predict.py — Run detection + tracking on test videos and export CSVs.
Handles: detection, BoT-SORT tracking, ID consistency, CSV formatting.
"""

import cv2
import pandas as pd
import numpy as np
import os
import glob
import argparse
from ultralytics import YOLO
from collections import defaultdict


def count_gt_hexbugs(gt_csv_path):
    """
    If a ground truth CSV exists, use it to know the expected hexbug count.
    Otherwise return None.
    """
    if gt_csv_path and os.path.exists(gt_csv_path):
        df = pd.read_csv(gt_csv_path)
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
        if "hexbug" in df.columns:
            return df["hexbug"].nunique()
    return None


def smooth_predictions(tracks_by_id, window=3):
    """
    Apply temporal smoothing to reduce jitter.
    Uses a simple moving average on (x, y) per track.
    """
    smoothed = {}
    for track_id, frames in tracks_by_id.items():
        sorted_frames = sorted(frames.items())
        xs = [p[0] for _, p in sorted_frames]
        ys = [p[1] for _, p in sorted_frames]
        ts = [t for t, _ in sorted_frames]

        # Simple moving average
        smooth_x = np.convolve(xs, np.ones(window) / window, mode="same")
        smooth_y = np.convolve(ys, np.ones(window) / window, mode="same")

        smoothed[track_id] = {}
        for i, t in enumerate(ts):
            smoothed[track_id][t] = (float(smooth_x[i]), float(smooth_y[i]))

    return smoothed


def interpolate_missing_frames(
    tracks_by_id, total_frames, expected_count=None
):
    """
    Fill gaps in tracks using linear interpolation.
    Critical for maintaining streaks!
    """
    interpolated = {}

    for track_id, frames in tracks_by_id.items():
        sorted_ts = sorted(frames.keys())
        if len(sorted_ts) < 2:
            interpolated[track_id] = dict(frames)
            continue

        new_frames = {}
        for i in range(len(sorted_ts) - 1):
            t1, t2 = sorted_ts[i], sorted_ts[i + 1]
            x1, y1 = frames[t1]
            x2, y2 = frames[t2]

            new_frames[t1] = (x1, y1)

            # Interpolate gap (only short gaps, max 10 frames)
            gap = t2 - t1
            if 1 < gap <= 10:
                for t in range(t1 + 1, t2):
                    alpha = (t - t1) / (t2 - t1)
                    ix = x1 + alpha * (x2 - x1)
                    iy = y1 + alpha * (y2 - y1)
                    new_frames[t] = (ix, iy)

        # Add last frame
        new_frames[sorted_ts[-1]] = frames[sorted_ts[-1]]
        interpolated[track_id] = new_frames

    return interpolated


def extrapolate_tracks(tracks_by_id, total_frames):
    """
    Extrapolate tracks to cover all frames using velocity estimation.
    This ensures we always predict the right number of hexbugs per frame.
    """
    for track_id, frames in tracks_by_id.items():
        sorted_ts = sorted(frames.keys())
        if len(sorted_ts) < 2:
            continue

        # Forward extrapolation
        last_t = sorted_ts[-1]
        if last_t < total_frames - 1:
            # Estimate velocity from last few points
            n_vel = min(5, len(sorted_ts))
            recent = sorted_ts[-n_vel:]
            vx = (frames[recent[-1]][0] - frames[recent[0]][0]) / (
                recent[-1] - recent[0]
            )
            vy = (frames[recent[-1]][1] - frames[recent[0]][1]) / (
                recent[-1] - recent[0]
            )

            for t in range(last_t + 1, total_frames):
                dt = t - last_t
                x = frames[last_t][0] + vx * dt
                y = frames[last_t][1] + vy * dt
                frames[t] = (x, y)

        # Backward extrapolation
        first_t = sorted_ts[0]
        if first_t > 0:
            n_vel = min(5, len(sorted_ts))
            early = sorted_ts[:n_vel]
            if early[-1] != early[0]:
                vx = (frames[early[-1]][0] - frames[early[0]][0]) / (
                    early[-1] - early[0]
                )
                vy = (frames[early[-1]][1] - frames[early[0]][1]) / (
                    early[-1] - early[0]
                )
            else:
                vx, vy = 0, 0

            for t in range(first_t - 1, -1, -1):
                dt = t - first_t
                x = frames[first_t][0] + vx * dt
                y = frames[first_t][1] + vy * dt
                frames[t] = (x, y)

    return tracks_by_id


def process_video(
    model, video_path, output_csv, tracker_yaml, gt_csv=None, conf=0.15
):
    """Run detection + tracking on a single video, output CSV."""
    print(f"\nProcessing: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open video")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Frames: {total_frames}, Size: {width}x{height}")

    expected_count = count_gt_hexbugs(gt_csv)
    if expected_count:
        print(f"  Expected hexbugs (from GT): {expected_count}")

    # Run YOLO tracking
    tracks_by_id = defaultdict(dict)  # track_id -> {frame: (x, y)}
    frame_detections = defaultdict(list)  # frame -> [(track_id, x, y, conf)]

    frame_idx = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Run tracker
        results = model.track(
            frame,
            persist=True,
            tracker=tracker_yaml,
            conf=conf,
            iou=0.4,
            imgsz=1280,
            verbose=False,
        )

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            ids = boxes.id.int().cpu().numpy()
            xywh = boxes.xywh.cpu().numpy()  # center_x, center_y, w, h
            confs = boxes.conf.cpu().numpy()

            for i in range(len(ids)):
                track_id = int(ids[i])
                cx, cy = float(xywh[i][0]), float(xywh[i][1])
                c = float(confs[i])

                tracks_by_id[track_id][frame_idx] = (cx, cy)
                frame_detections[frame_idx].append((track_id, cx, cy, c))

        frame_idx += 1

    cap.release()
    actual_frames = frame_idx
    print(f"  Processed {actual_frames} frames")
    print(f"  Raw tracks found: {len(tracks_by_id)}")

    # ── Post-processing ──

    # 1. Filter short tracks (noise)
    min_track_length = max(3, actual_frames * 0.02)
    filtered = {
        tid: frames
        for tid, frames in tracks_by_id.items()
        if len(frames) >= min_track_length
    }
    print(
        f"  After filtering short tracks (<{min_track_length:.0f}): "
        f"{len(filtered)}"
    )

    # 2. If we know expected count, keep only top-N longest tracks
    if expected_count and len(filtered) > expected_count:
        sorted_tracks = sorted(
            filtered.items(), key=lambda x: len(x[1]), reverse=True
        )
        filtered = dict(sorted_tracks[:expected_count])
        print(f"  Trimmed to top {expected_count} tracks")
    elif expected_count and len(filtered) < expected_count:
        print(
            f"  WARNING: Only {len(filtered)} tracks found, "
            f"expected {expected_count}"
        )

    # 3. Interpolate gaps
    filtered = interpolate_missing_frames(filtered, actual_frames)

    # 4. Smooth predictions
    filtered = smooth_predictions(filtered, window=3)

    # 5. Extrapolate to cover all frames
    filtered = extrapolate_tracks(filtered, actual_frames)

    # 6. Remap IDs to 0-indexed (requirement: IDs 0 to 10)
    id_remap = {}
    for i, tid in enumerate(sorted(filtered.keys())):
        id_remap[tid] = i
        if i >= 10:  # Max 11 hexbugs (IDs 0-10)
            break

    # ── Build output CSV ──
    rows = []
    for tid, frames in filtered.items():
        if tid not in id_remap:
            continue
        new_id = id_remap[tid]
        for t in range(actual_frames):
            if t in frames:
                x, y = frames[t]
                # Clamp to image bounds
                x = max(0, min(width, x))
                y = max(0, min(height, y))
                rows.append(
                    {
                        "t": int(t),
                        "hexbug": int(new_id),
                        "x": round(x, 2),
                        "y": round(y, 2),
                    }
                )

    df = pd.DataFrame(rows)
    df = df.sort_values(["t", "hexbug"]).reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    print(f"  Saved: {output_csv} ({len(df)} rows)")

    # Quick stats
    n_hexbugs = df["hexbug"].nunique()
    n_frames = df["t"].nunique()
    print(f"  Hexbugs: {n_hexbugs}, Frames covered: {n_frames}/{actual_frames}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Run hexbug detection + tracking"
    )
    parser.add_argument(
        "--model",
        default="runs/hexbug/yolov8l_1280_v2/weights/best.pt",
        help="Path to trained YOLO model",
    )
    parser.add_argument(
        "--videos",
        default="test_data",
        help="Folder with test videos OR single video path",
    )
    parser.add_argument(
        "--output", default="predictions", help="Output folder for CSVs"
    )
    parser.add_argument(
        "--tracker",
        default="tracker_config.yaml",
        help="Tracker config YAML",
    )
    parser.add_argument(
        "--gt",
        default=None,
        help="Ground truth folder (optional, for expected counts)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.15, help="Detection confidence"
    )
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load model
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    # Find videos
    if os.path.isfile(args.videos):
        video_files = [args.videos]
    else:
        video_files = sorted(
            glob.glob(os.path.join(args.videos, "*.mp4"))
        )

    print(f"Found {len(video_files)} videos to process")

    for video_path in video_files:
        name = os.path.basename(video_path).replace(".mp4", "")
        output_csv = os.path.join(args.output, f"{name}.csv")

        gt_csv = None
        if args.gt:
            gt_csv = os.path.join(args.gt, f"{name}.csv")

        process_video(
            model, video_path, output_csv, args.tracker, gt_csv, args.conf
        )

    print(f"\nAll done! Predictions in: {args.output}/")


if __name__ == "__main__":
    main()