import sys
from ultralytics import YOLO

if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("baseline", "distilled")
    weights = "yolov8n.yaml" if mode == "baseline" else "runs/distill_vits_v8n_200ep/exported_models/exported_last.pt"
    model = YOLO(weights)
    model.train(
        data="homeobjects.yaml", epochs=200, imgsz=512, batch=32,
        seed=42, deterministic=True, workers=4, device=0,
        project="runs", name=mode + "_v8n_vits_200ep", exist_ok=False,
    )
