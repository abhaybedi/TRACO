import os
import shutil
import random
import glob

random.seed(42)
BASE = "datasets2/hexbug"
VAL_RATIO = 0.15  # 15% validation

os.makedirs(f"{BASE}/images/val", exist_ok=True)
os.makedirs(f"{BASE}/labels/val", exist_ok=True)

images = glob.glob(f"{BASE}/images/train/*.jpg")
random.shuffle(images)
val_count = int(len(images) * VAL_RATIO)

for img_path in images[:val_count]:
    name = os.path.basename(img_path).replace(".jpg", "")
    lbl_path = f"{BASE}/labels/train/{name}.txt"
    shutil.move(img_path, f"{BASE}/images/val/{name}.jpg")
    if os.path.exists(lbl_path):
        shutil.move(lbl_path, f"{BASE}/labels/val/{name}.txt")

print(f"Moved {val_count} samples to validation.")