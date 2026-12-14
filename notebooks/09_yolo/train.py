import sys
from ultralytics import YOLO

if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("baseline", "distilled")
    weights = "yolov8n.yaml" if mode == "baseline" else "runs/distill/exported_models/exported_last.pt"
    model = YOLO(weights)
    model.train(
        data="homeobjects.yaml", epochs=100, imgsz=512, batch=32,
        seed=42, deterministic=True, workers=4, device=0,
        project="runs", name=mode + "_100ep", exist_ok=False,
    )
