# Fashion-MNIST Knowledge Distillation

本项目研究知识蒸馏（Knowledge Distillation, KD）中温度 `T`、蒸馏权重 `alpha` 和 `T^2` 梯度缩放对图像分类性能与置信度校准的影响。实验使用 Fashion-MNIST，在固定的数据划分上训练教师网络、普通学生、label smoothing 学生和多组 KD 学生，并同时报告 Accuracy、NLL 和 ECE。

当前状态：计划中的 **30 次正式训练已经全部完成**。模型选择只使用验证集 NLL；官方 10,000 张测试图片尚未用于模型选择或结果汇报。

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
| `results/gradient_check.csv` | 已生成的梯度核验结果。 |
| `results/training/` | 30 次正式训练及一次早期 smoke run 的 checkpoint、历史和验证预测。 |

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
- `data/` 已被 `.gitignore` 排除，但训练 checkpoint 尚未排除。上传仓库前应根据提交要求决定是否忽略 checkpoint，或使用 Git LFS。

## 9. 后续工作

训练阶段已经结束。后续需要：

1. 保持最终配置 `T=1, alpha=0.75` 不变，编写独立测试集评估脚本。
2. 对教师、普通学生、label smoothing 和最终 KD 的三个种子在官方测试集上各评估一次。
3. 保存测试 logits，并生成 Accuracy、NLL、ECE 的主表、均值/标准差和同种子配对差值。
4. 绘制可靠性图、温度/权重实验图和 `T^2` 消融图。
5. 分析教师正确/错误及高/低置信样本上的学生表现。

