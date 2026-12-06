# Fashion-MNIST Knowledge Distillation

本项目研究知识蒸馏（Knowledge Distillation, KD）中温度 `T`、蒸馏权重 `alpha` 和 `T^2` 梯度缩放对图像分类性能与置信度校准的影响。实验使用 Fashion-MNIST，在固定的数据划分上训练教师网络、普通学生、label smoothing 学生和多组 KD 学生，并同时报告 Accuracy、NLL 和 ECE。

当前状态：**30 次正式训练已经完成**。模型选择只使用验证集 NLL。最终配置冻结后，30 个 checkpoint 均在官方 10,000 张测试图片上评估一次，测试结果用于描述性比较，不参与模型选择。

## 1. 实验环境

本项目已在以下环境中运行：

| 项目 | 版本或配置 |
| --- | --- |
| 操作系统 | Windows 11, 64-bit |
| Conda 环境 | `ugc-minimal` |
| Python | 3.12.16 |
| PyTorch | 2.5.1+cpu |
| torchvision | 0.20.1+cpu |
| NumPy | 2.0.2 |
| 训练设备 | CPU（代码也支持 CUDA） |

可创建一个等价的 CPU 环境：

```powershell
conda create -n aisc5020 python=3.12 -y
conda activate aisc5020
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.0.2
```

如果使用支持 CUDA 的 PyTorch，训练脚本的默认 `--device auto` 会自动选择 GPU。

## 2. 数据与实验协议

- 数据集：Fashion-MNIST，10 类灰度服饰图片，尺寸为 `1 x 28 x 28`。
- 官方训练集：60,000 张。
- 项目训练集：54,000 张。
- 项目验证集：6,000 张，每类固定抽取 600 张。
- 官方测试集：10,000 张，仅在模型与超参数全部冻结后进行最终评估。
- 固定划分种子：`split_seed=2026`。
- 实验种子：`0、1、2`，控制模型初始化和训练数据顺序。
- 归一化统计量只从 54,000 张训练子集计算：mean `0.28600445`，std `0.35301167`。
- 不使用数据增强。
- 每个模型训练 20 个 epoch，使用 Adam，默认学习率 `1e-3`、batch size `128`。
- 每轮计算完整验证集的 Accuracy、NLL 和 15 个等宽置信区间的 ECE。
- 最佳 checkpoint 按验证集 NLL 选择。

首次运行时下载并检查数据：

```powershell
python -m src.data --download
```

数据已经下载后，不需要再次传入 `--download`：

```powershell
python -m src.data
```

## 3. 模型与损失

### 教师模型

`TeacherCNN` 使用三层卷积和一个两层分类器，共 110,474 个可训练参数。

### 学生模型

`StudentCNN` 使用两层较窄的卷积网络和一个线性分类器，共 5,130 个可训练参数，参数量约为教师的 4.64%。

### 蒸馏目标

项目使用以下损失：

```text
L = (1 - alpha) * CE(y, q_s(1))
    + alpha * T^2 * KL(p_t(T) || q_s(T))
```

其中 `T` 控制教师和学生软概率的平滑程度，`alpha` 控制真实标签损失与教师软目标损失的相对权重。`--no-temperature-square` 用于去掉 `T^2` 的消融实验。

Label smoothing 使用与 PyTorch 相同的定义：

```text
smoothed_target = (1 - epsilon) * one_hot + epsilon / K
```

本项目取 `epsilon=0.1`。

## 4. 代码用途

| 文件 | 用途 |
| --- | --- |
| `src/data.py` | 下载 Fashion-MNIST、生成固定的分层训练/验证划分、计算训练集归一化统计量并构造 DataLoader。默认不加载测试集。 |
| `src/models.py` | 定义教师 CNN、学生 CNN 和参数量统计函数。模型输出原始 logits。 |
| `src/losses.py` | 实现普通交叉熵、label smoothing 和 KD 损失，支持返回损失分量及关闭 `T^2` 缩放。 |
| `src/metrics.py` | 从完整预测集合计算 Accuracy、NLL 和 15-bin ECE。 |
| `src/gradient_check.py` | 使用解析公式、PyTorch autograd 和中心差分三种方式核验 KD 梯度。 |
| `src/train.py` | 统一训练入口，支持教师、普通学生、label smoothing 和 KD；按验证 NLL 保存最佳 checkpoint 和验证 logits。 |
| `src/evaluate_test.py` | 核对验证预测后，在冻结模型上运行一次官方测试集评估并保存 logits 与指标。 |
| `src/analyze_results.py` | 汇总验证/测试指标、同种子配对差值、测试图片 bootstrap 区间、教师分组与温度诊断，并生成结果图。 |
| `src/synthetic.py` | 运行真实类别概率已知的高斯合成实验，并保存汇总和图表。 |
| `report/g24-report/main.tex` | 英文项目报告的 LaTeX 源文件，参考文献、图表和编译后的 PDF 也保存在同目录。 |
| `results/gradient_check.csv` | 已生成的梯度核验结果。 |
| `results/training/` | 30 次正式训练及一次早期 smoke run 的 checkpoint、历史和验证预测。 |
| `results/test/` | 30 个模型的官方测试集预测和汇总指标。 |
| `results/analysis/`、`results/synthetic/` | 报告分析结果和合成实验结果。 |
| `reports/figures/` | 分析脚本与合成实验生成的图表。 |

运行梯度核验：

```powershell
python -m src.gradient_check --output results/gradient_check.csv
```

## 5. 训练命令

以下命令均应从项目根目录执行。

### 教师模型

```powershell
python -m src.train --mode teacher --epochs 20 --seed 0
```

### 普通学生基线

```powershell
python -m src.train --mode student --epochs 20 --seed 0
```

### Label smoothing 基线

```powershell
python -m src.train --mode label_smoothing --label-smoothing 0.1 --epochs 20 --seed 0
```

### KD 温度实验

教师 checkpoint 必须与学生使用相同的实验种子：

```powershell
python -m src.train `
  --mode kd `
  --epochs 20 `
  --seed 0 `
  --temperature 1 `
  --alpha 0.5 `
  --teacher-checkpoint results/training/teacher_seed0/best.pt
```

### 去 `T^2` 消融

```powershell
python -m src.train `
  --mode kd `
  --epochs 20 `
  --seed 0 `
  --temperature 4 `
  --alpha 0.5 `
  --no-temperature-square `
  --teacher-checkpoint results/training/teacher_seed0/best.pt
```

若要复现三种子实验，将 `--seed` 和教师路径中的 seed 同时改为 `0、1、2`。

## 6. 实验分类与结果目录

正式训练共 30 次：

| 实验类别 | 设置 | 次数 | 目录格式 |
| --- | --- | ---: | --- |
| 教师 | 普通交叉熵 | 3 | `teacher_seed{seed}` |
| 普通学生 | 普通交叉熵 | 3 | `student_seed{seed}` |
| Label smoothing | `epsilon=0.1` | 3 | `label_smoothing_eps0.1_seed{seed}` |
| KD 温度组 | `T in {1,2,4,8}`, `alpha=0.5`，带 `T^2` | 12 | `kd_T{T}_alpha0.5_t2_seed{seed}` |
| 去 `T^2` 消融 | `T=4`，`alpha=0.5` | 3 | `kd_T4_alpha0.5_no_t2_seed{seed}` |
| KD 权重组 | `T=1`，`alpha in {0.25,0.75}` | 6 | `kd_T1_alpha{alpha}_t2_seed{seed}` |

`results/training/smoke_teacher_seed0/` 是早期保存路径检查，不属于 30 次正式实验，也不应纳入统计。

每个正式实验目录包含：

| 文件 | 内容 |
| --- | --- |
| `best.pt` | 验证 NLL 最低的模型参数、优化器状态、配置、归一化统计量和验证指标。 |
| `history.json` | 20 个 epoch 的训练损失与验证 Accuracy/NLL/ECE。 |
| `validation_predictions.pt` | 最佳 checkpoint 在 6,000 张验证图片上的 logits、targets 和指标。 |

教师目录还包含 `train_teacher_logits_split2026.pt`。这是按训练样本位置缓存的教师 logits，供同一种子的多个 KD 实验复用。

## 7. 当前验证集结果

下表报告三种子的均值和样本标准差。Accuracy 以百分比表示；模型选择依据是平均验证 NLL，而不是 Accuracy 或 ECE。

| 配置 | Accuracy (%) | NLL | ECE |
| --- | ---: | ---: | ---: |
| Teacher | 91.29 +/- 0.05 | 0.236461 +/- 0.004179 | 0.010657 +/- 0.002423 |
| Student | 82.74 +/- 0.18 | 0.485563 +/- 0.011931 | 0.034017 +/- 0.006485 |
| Label smoothing, `epsilon=0.1` | 82.56 +/- 0.17 | 0.579454 +/- 0.011534 | 0.124912 +/- 0.010238 |
| KD, `T=1`, `alpha=0.5`, `T^2` | 82.73 +/- 0.24 | **0.475871 +/- 0.005616** | 0.028032 +/- 0.005480 |
| KD, `T=2`, `alpha=0.5`, `T^2` | 82.19 +/- 1.06 | 0.489039 +/- 0.025699 | **0.018864 +/- 0.004207** |
| KD, `T=4`, `alpha=0.5`, `T^2` | 81.44 +/- 0.24 | 0.513476 +/- 0.008653 | 0.027911 +/- 0.001785 |
| KD, `T=8`, `alpha=0.5`, `T^2` | 80.85 +/- 0.60 | 0.518889 +/- 0.003229 | 0.026155 +/- 0.005005 |
| KD, `T=4`, `alpha=0.5`, no `T^2` | 82.38 +/- 0.69 | 0.488201 +/- 0.016122 | 0.014968 +/- 0.002253 |
| KD, `T=1`, `alpha=0.25`, `T^2` | **82.81 +/- 0.17** | 0.476092 +/- 0.008208 | 0.029360 +/- 0.005067 |
| KD, `T=1`, `alpha=0.75`, `T^2` | 82.70 +/- 0.23 | **0.474675 +/- 0.002762** | **0.025440 +/- 0.003363** |

温度组首先在 `alpha=0.5` 下按三种子平均验证 NLL 选择出 `T*=1`。随后在 `T=1` 下比较 `alpha=0.25、0.5、0.75`，按相同规则选择出 `alpha*=0.75`。因此冻结的最终 KD 配置为：

```text
T = 1
alpha = 0.75
使用 T^2 缩放
```

当前结果也显示：

- 教师明显强于学生，满足蒸馏实验的基本前提。
- 最终 KD 配置相对普通学生降低了平均验证 NLL 和 ECE，但平均 Accuracy 基本持平。
- `epsilon=0.1` 的 label smoothing 在当前设置下没有改善验证结果，并产生明显低置信现象。
- 在固定 `T=4, alpha=0.5` 时，去掉 `T^2` 的结果优于保留 `T^2`；解释时应注意该操作也改变了软损失相对硬损失的有效梯度权重。

## 8. 可复现性与注意事项

- 不要改变 `split_seed=2026`，否则会得到不同的训练/验证划分。
- 同一种子的 KD 学生必须加载同一种子的教师 checkpoint。
- ECE 必须在完整预测集合上计算，不能对每个 mini-batch 的 ECE 求平均。
- `src/train.py` 不加载官方测试集，避免在模型选择阶段发生测试集泄漏。
- 重复运行相同配置会覆盖对应目录中的 `best.pt`、`history.json` 和 `validation_predictions.pt`。
- `data/` 被 `.gitignore` 排除，首次运行训练或测试评估前需要按第 2 节下载 Fashion-MNIST。正式训练 checkpoint 与验证预测已保存在 `results/training/` 并随仓库提供，用于复现冻结模型的测试集评估。

## 9. 最终评估状态

最终配置 `T=1, alpha=0.75` 按验证集 NLL 冻结后，官方测试集评估、结果汇总和图表生成已完成。测试集结果只用于描述性比较，不参与配置选择。

## 10. 测试集评估、分析与合成例子

测试集评估只在模型选择冻结后运行。最终配置为 `T=1, alpha=0.75`。

| 文件 | 用途 | 输出 |
| --- | --- | --- |
| `src/evaluate_test.py` | 先重算每个 `best.pt` 的验证集 logits 并与保存的结果核对（最大差 2.3e-5），再在官方测试集上对 30 个模型各评估一次 | `results/test/<run>/test_predictions.pt`, `results/test/test_metrics.csv` |
| `src/analyze_results.py` | 三种子均值/标准差、相对普通学生的同种子配对差值、测试图片 bootstrap 区间、教师分组分析、软标签熵与软项梯度范数随 T 的变化，以及报告中的三张图 | `results/analysis/summary.json`, `reports/figures/fmnist_*.pdf` |
| `src/synthetic.py` | 合成例子：3 类 2 维共协方差高斯，softmax 回归学生，oracle 与过度自信教师，n × alpha × T 网格各重复 50 次 | `results/synthetic/summary.json`, `reports/figures/synthetic_results.pdf` |

```powershell
python -m src.evaluate_test
python -m src.analyze_results
python -m src.synthetic
```

合成实验需要 SciPy 和 Matplotlib，分析脚本需要 Matplotlib。可在已有训练环境中安装：

`pip install scipy matplotlib`

报告实验的训练环境为 Python 3.12、PyTorch 2.5.1+cpu。测试评估和结果分析运行于 Python 3.13、PyTorch 2.15。

## 11. 外部代码参考

教师/学生 CNN 与蒸馏训练循环的结构参考了 PyTorch 官方知识蒸馏教程，固定版本为 [`pytorch/tutorials` commit `5277794075fd393cf24f139ac978f96bc06b5aa3`](https://github.com/pytorch/tutorials/tree/5277794075fd393cf24f139ac978f96bc06b5aa3/beginner_source/knowledge_distillation_tutorial.py)。数据加载与命令行组织参考了 [`pytorch/examples` commit `acc295dc7b90714f1bf47f06004fc19a7fe235c4`](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py)。本项目将其组织方式调整到 Fashion-MNIST，加入固定的分层训练/验证划分、训练集归一化、验证集 checkpoint 选择和多种子实验。知识蒸馏损失、label smoothing、ECE、梯度核验和合成实验按本项目公式与协议实现。

