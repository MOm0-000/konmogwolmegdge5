# 实验5：知识图谱补全

基于 PyTorch 独立实现 TransE、TransH 和 TransR，在 WN18 与 FB15k 数据集上进行链接预测实验，并比较三个模型在 FB15k 多对多（n-to-n）关系上的预测效果。


## 1. 仓库结构

```text
.
├── TransE.py                     # TransE 模型、训练与评估
├── TransH.py                     # TransH 模型、训练与评估
├── TransR.py                     # TransR 模型、内部 TransE 预训练及训练与评估
├── generate_relation_types.py    # 根据关系映射类型划分测试三元组
├── WN18/                         # WN18 数据集
├── FB15k/                        # FB15k 数据集
├── RESULT/                       # 实验运行截图
├── transe.pdf
├── transh.pdf
├── aaai2015_transr.pdf
├── 实验5-实验指导手册.md
├── 实验报告.docx
├── README.md
└── requirements.txt
```

三个模型分别独立实现，不使用 OpenKE 等现成的知识图谱嵌入框架。

## 2. 实验环境

本地实验环境：

- Ubuntu 22.04.5
- NVIDIA GeForce RTX 5070 Laptop GPU
- PyTorch 2.11.0+cu130

项目的第三方 Python 依赖仅为 PyTorch。建议根据自己的操作系统和 CUDA 环境选择合适的 PyTorch 安装方式。若已经安装可用的 PyTorch，可以直接使用原有环境。

## 3. 数据集

| 数据集 | 实体数 | 关系数 | 训练集三元组 | 验证集三元组 | 测试集三元组 |
|---|---:|---:|---:|---:|---:|
| WN18 | 40,943 | 18 | 141,442 | 5,000 | 5,000 |
| FB15k | 14,951 | 1,345 | 483,142 | 50,000 | 59,071 |

数据集目录包含实体和关系索引、训练集、验证集、测试集以及按 1-to-1、1-to-n、n-to-1、n-to-n 划分的测试三元组。数据集已在仓库内提供，无须重复下载。

## 4. 运行实验

在仓库根目录执行以下命令。这些命令与正式实验截图中的运行命令一致。

### TransE

```bash
python TransE.py --dataset WN18
python TransE.py --dataset FB15k
```

### TransH

```bash
python TransH.py --dataset WN18 --epochs 2000 --checkpoint checkpoints_paper/TransH_WN18_ep2000.pt
python TransH.py --dataset FB15k
```

WN18 实验将训练轮数由默认的 500 轮增加至 2000 轮；FB15k 使用默认参数。两组实验均使用 unif 负采样。

### TransR

```bash
python TransR.py --dataset WN18
python TransR.py --dataset FB15k
```

TransR 默认独立完成内部 TransE 预训练；WN18 使用 bern 负采样，FB15k 使用 unif 负采样。TransR 主模型采用 CPU 双精度的有序更新与约束修正，具备 CUDA 时可使用 GPU 进行预训练与评估。

三个脚本均根据验证集选择最佳模型，再在测试集上评估。模型权重自动保存至 `checkpoints_paper/`，不纳入 Git 版本控制。使用 `--help` 可查看各脚本支持的参数。

## 5. 实验结果

以下为 `RESULT/` 目录截图记录的测试集结果（头实体预测、尾实体预测合并计算）。Hits@10 越高越好，Mean Rank 越低越好。

### 链接预测

| 模型 | 数据集 | Raw Hits@10 | Raw Mean Rank | Filtered Hits@10 | Filtered Mean Rank |
|---|---|---:|---:|---:|---:|
| TransE | WN18 | 71.03% | 252.21 | 81.74% | 240.22 |
| TransE | FB15k | 38.16% | 238.13 | 51.29% | 111.37 |
| TransH | WN18 | 77.61% | 371.11 | 90.75% | 358.07 |
| TransH | FB15k | 40.61% | 219.78 | 56.81% | 88.02 |
| TransR | WN18 | 80.76% | 288.24 | 94.57% | 274.74 |
| TransR | FB15k | 42.03% | 214.01 | 59.91% | 77.62 |

- **Raw：** 直接对所有候选实体排名。
- **Filtered：** 排除训练集、验证集和测试集中其他已知正确的三元组，再对当前测试目标排名。

六组实验的 Raw Hits@10 和 Raw Mean Rank 均达到实验指导手册所规定的指标要求。

### FB15k 多对多关系预测（Raw Hits@10）

| 模型 | Head | Tail |
|---|---:|---:|
| TransE | 33.49% | 36.94% |
| TransH | 36.58% | 40.56% |
| TransR | 38.44% | 42.53% |

相较于 TransE，TransH 和 TransR 在 n-to-n 关系中均取得更高的头、尾实体预测命中率。

## 6. 参考资料

- [TransE — Translating Embeddings for Modeling Multi-relational Data (NeurIPS 2013)](transe.pdf)
- [TransH — Knowledge Graph Embedding by Translating on Hyperplanes (AAAI 2014)](transh.pdf)
- [TransR — Learning Entity and Relation Embeddings for Knowledge Graph Completion (AAAI 2015)](aaai2015_transr.pdf)
- [TransR 作者公开的 C++ 实现](https://github.com/Mrlyk423/KG2E/tree/master/TransR)
- [数据集来源 KGDatasets](https://github.com/ZhenfengLei/KGDatasets)
