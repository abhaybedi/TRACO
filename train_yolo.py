"""
train.py — Train YOLOv8-Large for hexbug detection.
Optimized for small object detection with proper augmentation.
"""

from ultralytics import YOLO
import os


def main():
    # Use YOLOv8-Large for better accuracy
    model = YOLO("yolov8l.pt")

    # Resolve absolute path to dataset YAML
    yaml_path = os.path.abspath("hexbug.yaml")

    model.train(
        data=yaml_path,
        epochs=150,
        imgsz=1280,  # Critical for small objects
        batch=4,  # Reduce if OOM with large model + 1280
        patience=30,  # More patience for convergence
        device=0,
        workers=4,
        project="runs/hexbug",
        name="yolov8l_1280_v2",
        # ── Optimizer ──
        optimizer="AdamW",
        lr0=0.0005,  # Slightly lower LR for large model
        lrf=0.01,  # Final LR = lr0 * lrf
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=5,
        # ── Augmentation (tuned for hexbugs) ──
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,  # Hexbugs rotate freely
        translate=0.15,
        scale=0.4,
        shear=2.0,
        fliplr=0.5,
        flipud=0.1,  # Small chance of vertical flip
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,  # Synthetic augmentation
        # ── Loss tuning ──
        box=7.5,  # Default, works well
        cls=0.5,  # Single class, less important
        dfl=1.5,
        # ── NMS ──
        nms=True,
        # ── Save ──
        save=True,
        save_period=25,  # Checkpoint every 25 epochs
        plots=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()