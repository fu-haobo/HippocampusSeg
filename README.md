# HippocampusSeg · 双侧海马分割

ISICDM 2026 多中心 T1 加权 MRI 海马体分割挑战赛，队伍历史最佳提交 **1202-2**。官方 B 集 111 例，**Dice 0.9196，HD95 1.1706**。克隆后可直接用仓库内两份权重分割单例 T1，或重建当次 B 集提交包。挑战赛影像和标注需自行获取。

## 安装

以下命令在仓库根目录运行。已用 Windows、Python 3.11.14、PyTorch 2.6.0+cu126、RTX 4060 Laptop GPU 复核提交结果。

```shell
git clone https://github.com/fu-haobo/HippocampusSeg.git
cd HippocampusSeg
conda create -n hippo_seg python=3.11 -y
conda activate hippo_seg
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU 环境可跳过 CUDA wheel 安装，直接安装 requirements，再使用 `--device cpu`。不同硬件或算子版本的浮点舍入可能影响少量边界体素；精确复现优先使用上述 GPU 配置和默认 batch size 12。

## 推理

**单例**。输入为三维 T1 NIfTI，输出路径使用新文件名。推理会统一方向、执行 v2 前景强度归一化、补零至 256×256，逐层分割后恢复原图方向和空间网格。规范方向下两个平面维度均须 ≤256，体素轴须正交。输出为 uint8，0 表示背景，1 和 2 沿用数据集的双侧海马标签。

```shell
python predict.py input.nii.gz outputs/hippocampus.nii.gz
```

**复现 B 集**。输入路径指向直接包含 `site1` 和 `site2` 的目录。官方分发包若有同名外层目录，请使用内层路径。目录中分别有 `site1/image/s1_image*.nii.gz`（27 例）及 `site2/image/s2_image*.nii.gz`（84 例）。

```shell
python predict.py hippo-datasetB-comp/hippo-datasetB-comp outputs/B --device cuda --zip outputs/10-1202-1.zip
python verify_submission.py outputs/10-1202-1.zip
```

ZIP 内为 `site1/label/s1_label*.nii.gz` 和 `site2/label/s2_label*.nii.gz`。校验程序逐例读取解压后的标签，汇总文件名、尺寸、affine 和体素值，与原始提交的摘要比对。成功时显示 `Match`。这项检查适用于完整的原版 B 集；B 集指标由主办方用隐藏标注计算。

## 最佳方案与权重

两个 E0+A 网络在同一病例划分上独立训练。每个模型分别对原图及前后翻转图计算三类 softmax 概率，翻转概率图还原后按 1:1 平均，再等权平均两个模型，最后取 argmax。单例和批处理均默认使用这套四路集成。没有额外的连通域过滤。

| 权重 | 训练 seed | 合格轮次 | 文件 SHA-256 |
|---|---:|---:|---|
| `weights/seed42.pt` | 42 | 84 | `6cca971c4971b5e935ab7d649cce506e1cbe6cde846d56429fd115548e59492f` |
| `weights/seed43.pt` | 43 | 93 | `b912f4ce7c853568a143a6e8b9b0a150826d30d778b7625ebfdf5eedfa0d5ae7` |

权重作为普通 Git 文件随仓库下载。每份包含模型 state dict、结构配置和轮次。网络输入为同一 T1 的三张相邻轴位切片，Enc3 用跨切片注意力聚合上下文，Enc2 的细尺度卷积分支向解码器补充邻片特征，预测中心切片。

## 从头训练

准备 `hippo-datasetA/{site1,site2}/{image,label}/`。文件名按站点配对，如 `site1/image/s1_image1.nii.gz` 与 `site1/label/s1_label1.nii.gz`。使用相同的 438 例原始数据与以下划分命令。生成清单后保持本机原始数据路径稳定。

```shell
python prepare_dataseta.py --data hippo-datasetA
python prepare_dataseta_v2.py
python split_dataseta_721.py --seed 42
python train_experiments.py --experiment E0 --source-site both --batch-size 12 --seed 42 --output runs/e0
python train_experiments.py --experiment E0 --source-site both --fine-fusion --batch-size 12 --seed 42 --reference runs/e0/best.pt --output runs/a42
python train_experiments.py --experiment E0 --source-site both --fine-fusion --batch-size 12 --seed 43 --reference runs/e0/best.pt --output runs/a43
```

两次 A 训练都使用 `processed_dataseta_v2/manifest_721.json`，site1 训练/验证/测试为 75/22/11，site2 为 231/66/33。训练默认 100 轮，每轮 4096 个切片样本。混合 E0 提供固定验证门槛。site2 Dice 与 HD95 达标且 HD95 全部有效时，按超过基线的最高 site1 Dice 保存 `best_site1_guarded.pt`。中断后在原训练命令末尾加 `--resume`。独立重训受硬件及随机性影响，轮次和分数可能不同。

若两次重训均产生合格权重，可把推理命令加上 `--weights runs/a43/best_site1_guarded.pt runs/a42/best_site1_guarded.pt`。使用自训权重时应单独评估其表现。检查单模型在 A 集有标注测试子集上的表现可运行：

```shell
python evaluate_dataseta.py --data processed_dataseta_v2 --manifest manifest_721.json --checkpoint runs/a42/best_site1_guarded.pt --split test --output predictions/a42
```

该评估命令使用单模型单视图；官方提交使用上文的 `predict.py`。复现已提交的分割结果请使用仓库自带权重。

## 来源

模型中的 UNetBlock、窗口化 Retention 和跨切片上下文模块沿用 CHR-PGRNet 的实现。第三方 MIT 许可及版权声明见 [licenses/CHR-PGRNet-MIT.txt](licenses/CHR-PGRNet-MIT.txt)。
