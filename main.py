import cv2
import pandas as pd
import os
import glob

# Configuration
INPUT_FOLDER = 'training_data'
OUTPUT_BASE = 'datasets/hexbug'
os.makedirs(f'{OUTPUT_BASE}/images/train', exist_ok=True)
os.makedirs(f'{OUTPUT_BASE}/labels/train', exist_ok=True)

# Find all videos (01 to 100)
video_files = glob.glob(os.path.join('training_data', 'training*.mp4'))
video_files.sort()

print(f"Found {len(video_files)} videos. Starting processing...")

for video_path in video_files:
    # Extract ID (e.g., training01)
    file_id = os.path.basename(video_path).replace('.mp4', '')
    csv_path = video_path.replace('.mp4', '.csv')
    
    if not os.path.exists(csv_path):
        print(f"Skipping {file_id}: CSV not found.")
        continue
        
    print(f"Processing {file_id}...")
    
    # Open video to get properties
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Load labels
    df = pd.read_csv(csv_path)
    
    # Process frames
    frame_idx = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        # 1. Save Image
        img_name = f"{file_id}_f{frame_idx:04d}.jpg"
        img_path = f'{OUTPUT_BASE}/images/train/{img_name}'
        cv2.imwrite(img_path, frame)
        
        # 2. Save Label (if exists for this frame)
        frame_data = df[df['t'] == frame_idx]
        if not frame_data.empty:
            label_path = f'{OUTPUT_BASE}/labels/train/{file_id}_f{frame_idx:04d}.txt'
            with open(label_path, 'w') as f:
                for _, row in frame_data.iterrows():
                    # Normalize: x_center, y_center, width, height
                    x_c = row['x'] / width
                    y_c = row['y'] / height
                    w, h = 0.04, 0.04 # Standard box size
                    f.write(f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
        
        frame_idx += 1
    
    cap.release()

print("preprocessing complete, check 'datasets'")