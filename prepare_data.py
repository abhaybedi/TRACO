import cv2
import pandas as pd
import os
import glob

INPUT_FOLDER = "training_data"
OUTPUT_BASE = "datasets2/hexbug"
BOX_SIZE_PX = 80  # Approx hexbug size in pixels (tune this!)
FRAME_STRIDE = 2  # Use every 2nd frame to reduce redundancy

os.makedirs(f"{OUTPUT_BASE}/images/train", exist_ok=True)
os.makedirs(f"{OUTPUT_BASE}/labels/train", exist_ok=True)

video_files = sorted(glob.glob(os.path.join(INPUT_FOLDER, "training*.mp4")))
print(f"Found {len(video_files)} videos.")

for video_path in video_files:
    file_id = os.path.basename(video_path).replace(".mp4", "")
    csv_path = video_path.replace(".mp4", ".csv")

    if not os.path.exists(csv_path):
        print(f"Skipping {file_id}: CSV not found.")
        continue

    print(f"Processing {file_id}...")
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    df = pd.read_csv(csv_path)
    # Normalize column names (your CSV has an unnamed index column)
    df.columns = [c.strip() for c in df.columns]

    frame_idx = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Frame stride: skip frames to reduce dataset size
        if frame_idx % FRAME_STRIDE != 0:
            frame_idx += 1
            continue

        frame_data = df[df["t"] == frame_idx]
        # Only save frames that HAVE annotations (cleaner training)
        if frame_data.empty:
            frame_idx += 1
            continue

        img_name = f"{file_id}_f{frame_idx:04d}.jpg"
        cv2.imwrite(f"{OUTPUT_BASE}/images/train/{img_name}", frame)

        label_path = f"{OUTPUT_BASE}/labels/train/{file_id}_f{frame_idx:04d}.txt"
        with open(label_path, "w") as f:
            for _, row in frame_data.iterrows():
                x_c = row["x"] / width
                y_c = row["y"] / height
                w = BOX_SIZE_PX / width
                h = BOX_SIZE_PX / height
                # Clip to [0,1]
                x_c = min(max(x_c, 0), 1)
                y_c = min(max(y_c, 0), 1)
                f.write(f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")

        frame_idx += 1

    cap.release()

print("Preprocessing complete.")