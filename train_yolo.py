from ultralytics import YOLO

def main():
    # YOLOv8m gives best accuracy/speed tradeoff for this task
    # Use yolov8s.pt if GPU is small, yolov8l.pt if you have a strong GPU
    model = YOLO("yolov8m.pt")

    model.train(
        data="hexbug.yaml",
        epochs=100,
        imgsz=1280,         # Hexbugs are small → bigger imgsz helps a LOT
        batch=8,            # Reduce if OOM
        patience=20,        # Early stopping
        device=0,           # GPU 0, or 'cpu'
        project="runs/hexbug",
        name="yolov8m_1280",
        # Augmentations tuned for small object tracking
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,       # Hexbugs rotate
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        # Optimizer
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
    )

if __name__ == "__main__":
    main()