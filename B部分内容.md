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
在 Oxford Flowers-102 数据集上对 8 种主流图像分类模型进行微调与横向对比，从精度（测试 Top-1）、参数量、单图推理延迟、模型体积四个维度评估，为后续**阶段三（知识蒸馏）、阶段四（量化 + 剪枝）、阶段五（ONNX 轻量化部署）** 选定老师模型与部署模型。
  **设置**：
- **数据集**：Oxford Flowers-102，102 个细粒度花卉类别
  - 训练集：`trnid + valid` 共 **2040 张**（20 张/类，标准协议）
  - 测试集：`tstid` 共 **6149 张**（官方留出集，训练全程未见过）
- **统一训练协议**：
  - 优化器 AdamW，`lr=3e-4`，`weight_decay=1e-4`
  - `30 epoch`，`batch=32`，`CosineAnnealingLR` 余弦退火
  - 损失 `CrossEntropyLoss`，随机种子 `42`
  - 增强：`RandomResizedCrop` + 水平翻转 + `ColorJitter` + ImageNet 归一化
- **输入尺寸**：统一 224×224（InceptionV3 为 299×299，故其延迟明显偏高）
- **训练平台**：前 5 个模型在 Google Colab T4，后 3 个模型（Swin-T / ViT-B / VGG16）在 AutoDL vGPU-32GB
- **口径说明**：参数量与体积与硬件无关、可精确比较；推理延迟因两台机器 GPU 不同，仅作量级参考。
### 2.1.训练结果

| 模型                    |  测试 Top-1  |  参数量(M)  | 单图延迟(ms) | 模型体积(MB) |    训练平台     |
| --------------------- | :--------: | :------: | :------: | :------: | :---------: |
| **MobileNetV3-Large** | **94.60%** |   4.33   |   6.0    |   17.3   |  Colab T4   |
| ResNet-50             |   94.34%   |  23.72   |   5.6    |   94.9   |  Colab T4   |
| Swin-T                |   94.15%   |   27.6   |   7.9    |  110.4   | AutoDL vGPU |
| InceptionV3           |   92.97%   |  25.32   |   16.6   |  101.3   |  Colab T4   |
| ShuffleNetV2-x1.0     |   92.60%   | **1.36** |   6.3    | **5.4**  |  Colab T4   |
| AlexNet               |   85.38%   |  57.42   |   1.2    |  229.7   |  Colab T4   |
| ViT-B/16              |   72.65%   |  85.88   |   3.9    |  343.5   | AutoDL vGPU |
| VGG16                 |   45.73%   |  134.68  |   1.7    |  538.7   | AutoDL vGPU |

  **精度排名**
  
| 名次  | 模型                | 测试 Top-1 |     类型      |
| :-: | ----------------- | :------: | :---------: |
|  1  | MobileNetV3-Large |  94.60%  |   轻量 CNN    |
|  2  | ResNet-50         |  94.34%  |   经典 CNN    |
|  3  | Swin-T            |  94.15%  | Transformer |
|  4  | InceptionV3       |  92.97%  |   经典 CNN    |
|  5  | ShuffleNetV2-x1.0 |  92.60%  |   轻量 CNN    |
|  6  | AlexNet           |  85.38%  |   经典 CNN    |
|  7  | ViT-B/16          |  72.65%  | Transformer |
|  8  | VGG16             |  45.73%  |   经典 CNN    |
  

### 2.2 关键结论
- **精度冠军 = MobileNetV3-Large（94.60%）**：以仅 4.33M 参数量夺冠，比第二名 ResNet-50（23.72M）**轻 5.5 倍**，精度反而更高，是「精度/效率」双优模型。
- **部署首选 = ShuffleNetV2-x1.0（92.60%）**：全表最轻（**1.36M 参数量、5.4MB 体积**），精度与冠军仅差 2.0%，最适合移动端/边缘部署，也是阶段三蒸馏的**学生模型**。
- **Transformer 表现分化**：Swin-T（94.15%）不输 CNN，但 ViT-B（72.65%）在 2040 张小数据集上明显欠拟合——ViT 是数据饥渴型，小数据下不如 CNN，符合预期。
- **InceptionV3 延迟最高（16.6ms）**：因输入为 299×299 计算量大，且参数量偏大，性价比低。
- **AlexNet 体积虚胖（229.7MB）**：三卷积层堆叠导致参数虽不多但占空间大，精度又低，已过时。
### 2.3.两个异常模型
- **VGG16 = 45.73%（异常）**：远低于 ~90% 预期。原因是 VGG16 无 BatchNorm、分类头为 4096 维三层大结构且 `classifier[6]` 从头随机初始化，在 2040 张图上 30 epoch 未收敛。本项目后续蒸馏/部署不走 VGG16，不影响进度；如需可在时间允许时用更低学习率重跑。
- **ViT-B/16 = 72.65%（偏低）**：Transformer 在小数据上欠拟合所致，属正常现象而非 bug，正好反衬「细粒度小数据集更适合 CNN」。
## 2.4.知识蒸馏选型（衔接阶段三）

- **老师模型 = MobileNetV3-Large（94.60%）**：精度最高、且本身轻量，适合当老师。
- **学生模型 = ShuffleNetV2-x1.0（92.60%）**：全表最轻、最适合部署
- **蒸馏目标**：让学生（1.36M）逼近老师精度，力争 **93%~94%**，同时保持 1.36M 的轻量体积。
- **蒸馏参数**：温度 `T=4`，交叉熵权重 `α=0.3`，30 epoch。

## 2.5.结论
八模型对比显示：**轻量级 CNN（MobileNetV3、ShuffleNetV2）在 Flowers-102 细粒度任务上以远小于经典大模型的体积，达到了同级甚至更高的精度**，是移动端部署的最优解。经典模型（ResNet-50、InceptionV3）精度稳健但体积偏大；Transformer 中 Swin-T 表现优秀而 ViT-B 受数据量限制。下一步（阶段三）以 MobileNetV3-Large 为老师、ShuffleNetV2-x1.0 为学生进行知识蒸馏，进一步压缩部署成本。
### 2.6.阶段2的过程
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
![[Pasted image 20261207142149.png]]
模型：vgg16
![[Pasted image 20261207135434.png]]
模型：vit_b16
![[Pasted image 20261207135414.png]]

结果
![[Pasted image 20261207200308.png]]
![[Pasted image 20261207142303.png]]



# 阶段三：知识蒸馏

**目标**：以表现最好的大模型（Swin-T / ViT-B / ResNet-50）作教师，蒸馏到小模型（MobileNetV3 / ShuffleNetV2），在精度损失尽量小的前提下压缩模型。

**结果（待填）**：……

# 阶段四：INT8 量化与结构化剪枝

**目标**：对选定小模型做 INT8 量化与结构化剪枝，对比精度、体积、延迟的变化。

**结果（待填）**：……

# 阶段五：ONNX 导出与 FastAPI 推理服务

**目标**：将最终模型导出 ONNX，封装 FastAPI 推理服务供后端调用，并用 Grad-CAM 做可解释性可视化。

**结果（待填）**：……
