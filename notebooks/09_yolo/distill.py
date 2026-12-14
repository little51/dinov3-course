import lightly_train

if __name__ == "__main__":
    lightly_train.pretrain(
        out="runs/distill_vits_v8n_200ep",
        data="data/homeobjects-3K/images/train",
        model="ultralytics/yolov8n.yaml",
        method="distillation",
        method_args={"teacher": "dinov3/vits16"},
        epochs=200,
        batch_size=16,
        num_workers=4,
        devices=1,
        accelerator="gpu",
        precision="16-mixed",
        seed=42,
        transform_args={"image_size": (224, 224)},
    )
