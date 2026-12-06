# SAM3用于Kvasir-SEG息肉分割

## 基本情况

本实验使用SAM3结合LoRA，在Kvasir-SEG内镜息肉分割数据集上进行微调。数据集包含1000张内镜图像及对应掩码，训练输入为448×448。

SAM3属于提示分割模型。本实验由真实掩码自动计算边界框作为提示，模型根据该提示生成精细掩码。因此，这一结果反映的是“已知病灶大致位置后的分割质量”，不能视为无提示的自动息肉分割结果。

为便于比较，SAM3与项目中的DINOv3实验使用相同的数据划分和输入尺寸。

| 方法 | 验证Dice | 说明 |
|---|---:|---|
| DINOv3ViT-L/16 | 0.9352 | 端到端输出息肉掩码 |
| **SAM3Huge+LoRA** | **0.9461** | 第9轮最佳；边界框提示分割 |

当前SAM3结果比DINOv3高0.0109，即1.09个Dice点。

> 两种方法的输入条件不完全相同：DINOv3直接从图像输出掩码；SAM3在验证时使用边界框提示。因此，本结果说明SAM3在提示分割条件下表现更好，不能直接表述为SAM3在无提示自动分割中超过DINOv3。

## 实践步骤

### 1.准备数据

Kvasir-SEG数据目录应包含图像和对应掩码：

```text
Kvasir-SEG/
├── images/
└── masks/
```

### 2.安装环境

建议创建名为`sam3`的虚拟环境，安装CUDA版PyTorch、Transformers、PEFT和SAM3所需依赖。模型名称为：

```text
jetjodh/sam3
```

### 3.训练LoRA适配器

```bash
conda activate sam3
python sam3_kvasir_lora.py \
  --epochs 100 \
  --val-n 200 \
  --seed 42 \
  --patience 10 \
  --out sam3_kvasir_dinov3split_seed42
```

训练会在验证Dice连续10轮不提升时自动停止，并将最佳LoRA权重保存到：

```text
sam3_kvasir_dinov3split_seed42/best/
```

### 4.查看结果

训练指标保存在：

```text
sam3_kvasir_dinov3split_seed42/metrics.json
```

LoRA权重保存在：

```text
sam3_kvasir_dinov3split_seed42/best/adapter_model.safetensors
```

若需要展示分割效果，可运行：

```bash
conda activate sam3
python visualize_sam3_kvasir.py
```

可视化图按“原图｜真值掩码｜原始SAM3｜LoRA-SAM3”的顺序保存。

## 结果边界

当前实验适合验证SAM3经LoRA微调后对内镜息肉边界的适配能力。若用于实际自动流程，还需要额外提供病灶位置，例如通过人工框选或检测模型先得到边界框，再由SAM3完成精细分割。