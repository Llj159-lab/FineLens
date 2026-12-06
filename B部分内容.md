# 阶段一：环境准备与数据管线
本阶段是整个项目的「地基」，要完成三件事：

1. **搭好训练环境**：在 Google Colab 上配置 GPU、装好 PyTorch/timm 等依赖，跑通「能用 GPU 训练」；
2. **备好数据**：下载并整理牛津 **Flowers-102** 数据集（8189 张花卉图、102 类），校验划分正确；
3. **跑出基线**：用 ResNet-50 微调出一个基线模型，记录 Top-1 准确率，作为后面 8 模型对比、蒸馏、量化、剪枝的「对照组」。

**一句话验收标准**：从零跑通「环境 → 数据 → 数据管线 → 基线训练」，拿到一个可复现的 Top-1 数字。

### 1.1 数据集简介
Oxford **Flowers-102**：102 种花卉，共 **8189** 张图片。官方划分：训练 1020 / 验证 1020 / 测试 6149。标签存于 `imagelabels.mat`，划分存于 `setid.mat`。

### 1.2 下载与解压、校验
数据来源：牛津 VGG 官网 `https://www.robots.ox.ac.uk/~vgg/data/flowers/102/`，共 3 个文件：`102flowers.tgz`（图片）、`imagelabels.mat`（标签）、`setid.mat`（划分），解压得到 `jpg/` 图片文件夹。
![[Pasted image 20261206230425.png]]

## 1.3.数据管线实现
1.3.1.**Flowers102 Dataset 类**
自定义 `Flowers102(Dataset)`：按 `split`（train/val/test）从 `setid.mat` 取图片索引，图片路径为 `data/jpg/image_XXXXX.jpg`，标签从 `imagelabels.mat` 读取并转成 0~101。
1.3.2.**数据增强**
- 训练集：`RandomResizedCrop(224)` + `RandomHorizontalFlip` + `ColorJitter` + `Normalize`
- 验证/测试集：`Resize(256)` + `CenterCrop(224)` + `Normalize`
- 归一化用 ImageNet 均值/标准差 `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`（因为用的是 ImageNet 预训练权重）
1.3.3.**管线验证**
![[Pasted image 20261206233548.png]]

## 1.4.基线训练（ResNet-50）
1.4.1.**训练配置**

| 配置项 | 值 |
|--------|----|
| 模型 | ResNet-50（ImageNet 预训练，最后一层换成 102 类） |
| 优化器 | AdamW，lr=3e-4，weight_decay=1e-4 |
| 损失函数 | CrossEntropyLoss（label_smoothing=0.1） |
| batch size / epoch | 32 / 30 |
| 输入尺寸 | 224×224 |
| 随机种子 | 42 |
1.4.2.**训练过程**
![[Pasted image 20261206233603.png]]
1.4.3.**训练结果**
- 最佳验证 Top-1 = **89.41%**（出现在 epoch 21，该轮权重已自动保存为 `resnet50_best.pth`）；
- 实际训练 **28 个 epoch**（计划 30 个）：最后两轮因 Colab 免费版限流、云盘读写变慢而提前停止；最佳成绩在 epoch 21 已出现，提前停止不损失有效结果；
- 训练损失从 **4.13** 稳定下降到 **1.09**，全程未发散。

## 1.5.结果记录
云盘文件清单（`MyDrive/finelens/`）：
- `data/jpg/`：8189 张花卉图片
- `data/imagelabels.mat`、`data/setid.mat`：标签与官方划分
- `checkpoints/resnet50_best.pth`：最佳权重（epoch 21，验证 Top-1 89.41%）
- `baseline.txt`：基线记录
![[Pasted image 20261206235220.png]]

**本阶段指标记录：**

| 指标         | 值                             |
| ---------- | ----------------------------- |
| 最佳验证 Top-1 | **89.41%**（epoch 21）          |
| 训练设备       | Tesla T4（Colab 免费 GPU）        |
| 训练总耗时      | 约 35 分钟（28 轮，含最后两轮限流卡顿）       |
| 权重文件       | checkpoints/resnet50_best.pth |
| 基线记录文件     | baseline.txt                  |

> **说明**：本阶段仅用官方 `trnid`（1020 张，约 10 张/类）训练，所以 Top-1 在 87~89% 左右，属于「小数据基线」。阶段二改用标准协议（`trnid + valid` 共 2040 张，20 张/类）重训全部模型，Top-1 可达 96% 左右；两者不冲突，阶段一只是验证管线跑通。



# 阶段二：八模型对比训练

**目标**：用同一套训练协议，在 Flowers-102 上微调 8 个模型，评测各自的测试 Top-1、参数量、单图耗时、模型大小，产出对比表，作为后续蒸馏 / 量化 / 剪枝的选型依据。

**训练协议**：训练集 = `trnid + valid`（2040 张，20 张/类），测试集 = `tstid`（6149 张）；AdamW lr=3e-4、CosineAnnealingLR、CrossEntropyLoss(label_smoothing=0.1)、30 epoch、batch 32、seed 42。

| 模型                | 测试 Top-1 | 参数量(M) | 单图耗时(ms) | 模型大小(MB) |
| ----------------- | :------: | :----: | :------: | :------: |
| AlexNet           |          |        |          |          |
| VGG16             |          |        |          |          |
| Inception-v3      |          |        |          |          |
| ResNet-50         |          |        |          |          |
| MobileNetV3-Large |          |        |          |          |
| ShuffleNetV2 1.0x |          |        |          |          |
| ViT-B/16          |          |        |          |          |
| Swin-T            |          |        |          |          |

**结果分析（待填）**：……
模型：alexnet
![[Pasted image 20261207010501.png]]
模型：MobileNetV3-Large
![[Pasted image 20261207012003.png]]
模型：shufflenet_v2_x1_0
![[Pasted image 20261207013415.png]]
模型：inception_v3
![[Pasted image 20261207020449.png]]
模型：resnet50
![[Pasted image 20261207004746.png]]
模型：swin_t

模型：vgg16

模型：vit_b16





---

# 阶段三：知识蒸馏

**目标**：以表现最好的大模型（Swin-T / ViT-B / ResNet-50）作教师，蒸馏到小模型（MobileNetV3 / ShuffleNetV2），在精度损失尽量小的前提下压缩模型。

**结果（待填）**：……

# 阶段四：INT8 量化与结构化剪枝

**目标**：对选定小模型做 INT8 量化与结构化剪枝，对比精度、体积、延迟的变化。

**结果（待填）**：……

# 阶段五：ONNX 导出与 FastAPI 推理服务

**目标**：将最终模型导出 ONNX，封装 FastAPI 推理服务供后端调用，并用 Grad-CAM 做可解释性可视化。

**结果（待填）**：……
