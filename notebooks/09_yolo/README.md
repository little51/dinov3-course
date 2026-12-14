# 将DINOv3的特征提取能力蒸馏给YOLO

本例使用Lightly-Train，将DINOv3 ViT-S/16的图像特征蒸馏到YOLOv8n，再使用HomeObjects-3K数据集的检测标注进行微调。通过与随机初始化的YOLOv8n对照，观察无标签蒸馏对目标检测的影响。

流程：

```text
训练图片（不使用标签）
        ↓
DINOv3教师（冻结） → 图像特征
        ↓                  ↓
YOLOv8n学生（训练）→ 学习教师特征
        ↓
导出蒸馏后的YOLO权重
        ↓
使用图片和检测标注微调 → 验证集评价
```

对照组不经过蒸馏，从随机初始化的YOLOv8n开始，使用相同的标注数据和训练设置训练。

## 环境

本例使用Python 3.11、PyTorch 2.6.0（CUDA 12.4）、Lightly-Train 0.18.1和Ultralytics 8.4.237。需要支持CUDA的NVIDIA显卡及相应驱动。

在本项目目录下创建环境并安装依赖：

```bash
conda create -n yolo-distill python=3.11 -y
conda activate yolo-distill
pip install -r requirements.txt
```

检查PyTorch是否能使用GPU：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

输出`True`表示PyTorch检测到可用的CUDA设备。依赖版本已在本次训练环境中使用；在其他平台安装CUDA版PyTorch时，可能需要根据驱动和平台调整安装方式。

## 数据准备

本例使用[HomeObjects-3K](https://docs.ultralytics.com/datasets/detect/homeobjects-3k/)室内物体检测数据集，包含床、沙发、椅子、桌子等12类目标。数据集划分为2283张训练图片和403张验证图片。

下载[数据集压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/homeobjects-3K.zip)，将其内容解压到本项目的`data/homeobjects-3K/`目录。整理后的结构如下：

```text
data/homeobjects-3K/
├── images/
│   ├── train/     # 蒸馏和检测训练使用的图片
│   └── val/       # 检测验证图片
└── labels/
    ├── train/     # 训练图片对应的检测标注
    └── val/       # 验证图片对应的检测标注
```

`homeobjects.yaml`中记录了数据集相对路径和类别名称。蒸馏阶段只读取`images/train/`，不使用检测标注；检测训练阶段同时使用训练图片和标注。请在本项目目录下运行程序，以便正确解析相对路径。

## 运行

依次执行无标签蒸馏、对照组训练和蒸馏组微调：

```bash
python distill.py
python train.py baseline
python train.py distilled
```

首次蒸馏时，Lightly-Train会下载DINOv3教师模型权重并缓存；后续运行可复用缓存。下载需要联网。`distill.py`默认使用新的输出目录`runs/distill/`，该目录已存在时不会自动覆盖；重新蒸馏前请自行备份或移走旧目录。

蒸馏后的学生权重保存在：

```text
runs/distill/exported_models/exported_last.pt
```

`train.py distilled`会加载该文件，因此要先完成蒸馏。训练期间程序每轮输出损失和验证指标，并保存检测模型权重。实际输出目录由Ultralytics的运行设置决定；本次环境下两组分别位于`runs/detect/runs/baseline_100ep/`和`runs/detect/runs/distilled_100ep/`，目录内的`weights/`包含`best.pt`和`last.pt`。

## 代码做了什么

`distill.py`使用`lightly_train.pretrain()`创建蒸馏任务，指定：

```python
model="ultralytics/yolov8n.yaml"
method="distillation"
method_args={"teacher": "dinov3/vits16"}
```

教师DINOv3保持冻结，学生YOLO根据教师的特征学习表示。蒸馏不需要类别或边界框标签，但也不会直接得到可用的目标检测能力，仍需使用标注数据进行微调。

`train.py`根据命令行参数选择初始化方式：

```python
weights = "yolov8n.yaml" if mode == "baseline" else "runs/distill/exported_models/exported_last.pt"
```

`baseline`使用随机初始化的YOLOv8n；`distilled`使用蒸馏权重。两组使用同一套检测训练参数和独立验证集。这里的对照组不是加载COCO预训练检测权重的YOLO，因此不能直接将本例解释为与官方预训练模型的比较。

## 常调参数

蒸馏参数在`distill.py`中设置：

```python
epochs=50                 # 蒸馏轮数
batch_size=16             # 蒸馏批大小
transform_args={"image_size": (224, 224)}
```

检测训练参数在`train.py`中设置：

```python
epochs=100                # 检测训练轮数
imgsz=512                 # 检测输入尺寸
batch=32                  # 检测批大小
seed=42                   # 随机种子
```

显存不足时，可减小批大小。批大小变化会改变训练过程，不保证检测效果提高；比较两组时应保持相同的检测训练设置。单种子对比只能提供初步观察，要判断结果是否稳定还需多个种子重复实验。

## 常见问题

- 教师权重下载失败：检查网络，重新执行蒸馏前先处理已创建的输出目录。
- 找不到数据集：确认当前工作目录是本项目目录，且`data/homeobjects-3K/`的图片和标签目录结构正确。
- 找不到蒸馏权重：先完成`python distill.py`，确认导出文件存在，再运行蒸馏组微调。
- 显存不足：降低对应阶段的`batch_size`或`batch`。
- GPU不可用：先检查NVIDIA驱动和CUDA版PyTorch，再用上面的命令检查CUDA是否可用。
