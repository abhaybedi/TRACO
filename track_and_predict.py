import os
import glob
import cv2
import pandas as pd
from ultralytics import YOLO

MODEL_PATH = "trained-models/train-4/weights/best.pt"
TRACKER_CFG = "botsort_custom.yaml"
INPUT_FOLDER = "test_after_train"      # Folder with challenge .mp4 files
OUTPUT_FOLDER = "predictions"
CONF_THRESH = 0.25
IOU_THRESH = 0.5
IMG_SIZE = 1280

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def process_video(model, video_path, out_csv):
    """Run tracking on one video and write CSV in submission format."""
    cap = cv2.VideoCapture(video_path)
    rows = []
    idx_counter = 0
    frame_idx = 0

    # persist=True keeps tracking state across frames
    results = model.track(
    source=video_path,
    tracker=TRACKER_CFG,
    conf=CONF_THRESH,
    iou=IOU_THRESH,
    imgsz=IMG_SIZE,
    persist=True,
    stream=True,
    verbose=False,
    save=True,           # 🆕 Saves annotated video
    project="viz",       # 🆕 Output folder
    name="tracked",      # 🆕 Subfolder name
)

    for r in results:
        if r.boxes is None or r.boxes.id is None:
            frame_idx += 1
            continue

        boxes = r.boxes.xywh.cpu().numpy()  # center x, center y, w, h
        ids = r.boxes.id.cpu().numpy().astype(int)

        # Remap IDs to start from 0 (task requires 0-10)
        for (x, y, w, h), tid in zip(boxes, ids):
            rows.append({
                "": idx_counter,
                "t": frame_idx,
                "hexbug": int(tid) - 1,  # BoT-SORT IDs start at 1
                "x": float(x),
                "y": float(y),
            })
            idx_counter += 1
        frame_idx += 1

    cap.release()

    df = pd.DataFrame(rows)

    # IMPORTANT: Cap IDs at 10 (task constraint → -100 penalty otherwise)
    if not df.empty and df["hexbug"].max() > 10:
        print(f"  WARNING: {df['hexbug'].max()+1} IDs detected, remapping...")
        # Keep the most frequent IDs
        top_ids = df["hexbug"].value_counts().head(11).index.tolist()
        df = df[df["hexbug"].isin(top_ids)].reset_index(drop=True)
        id_map = {old: new for new, old in enumerate(sorted(top_ids))}
        df["hexbug"] = df["hexbug"].map(id_map)
        df[""] = range(len(df))

    df.to_csv(out_csv, index=False)
    print(f"  -> {out_csv} ({len(df)} rows, {df['hexbug'].nunique()} IDs)")

def main():
    model = YOLO(MODEL_PATH)
    videos = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.mp4")))
    print(f"Found {len(videos)} videos.")

    for vp in videos:
        name = os.path.basename(vp).replace(".mp4", "")
        out_csv = os.path.join(OUTPUT_FOLDER, f"{name}.csv")
        print(f"Processing {name}...")
        process_video(model, vp, out_csv)

    print("Done!")

if __name__ == "__main__":
    main()