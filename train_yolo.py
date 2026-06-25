from ultralytics import YOLO

def main():
    #  best accuracy/speed tradeoff for tHIS
    
    model = YOLO("yolov8m.pt")

    model.train(
        data="hexbug.yaml",
        epochs=100,
        imgsz=1280,         #  bigger imgsz helps a LOT cause small hexbugs
        batch=8,            
        patience=20,        
        device=0,       # GPU 0, or 'cpu'
        project="runs/hexbug",
        name="yolov8m_1280",
        # augmentations tuned for small object tracking
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,       # hexbugs rotate
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        # optimizer
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
    )

if __name__ == "__main__":
    main()