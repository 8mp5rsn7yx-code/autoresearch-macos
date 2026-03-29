# autoresearch-macos 使用指南

## 项目目标

让 AI 在无人监督下**自动进行 LLM 训练实验**：修改代码 → 训练 5 分钟 → 评估 val_bpb → 保留或丢弃 → 循环往复。可夜间挂机，早上查看实验日志和（hopefully）更优模型。

## 当前示例任务

### 训练任务
- **任务类型**：GPT 语言模型预训练（next-token prediction）
- **数据集**：`karpathy/climbmix-400b-shuffle`（Hugging Face）
- **Tokenizer**：BPE，vocab size 8192
- **序列长度**：2048

### 模型架构
- GPT-style decoder-only transformer（源自 [nanochat](https://github.com/karpathy/nanochat)）
- 默认由 `train.py` 顶部的 `DEPTH`、`ASPECT_RATIO`、`HEAD_DIM` 等决定；当前默认约 **千万级** 参数（例如 4 层、256 维时约 11M+），Muon + AdamW 优化器

### 评估指标
- **val_bpb**（validation bits per byte）— 越低越好，与 vocab size 无关，便于比较不同架构

## 执行分析和调整的 Agent

**项目本身不指定具体模型**。由用户选择任意 coding agent（Claude、Codex / GPT、Cursor 等）执行 autonomous research。只需在 IDE 中打开本仓库，让该 agent 阅读 `program.md` 并按提示启动实验。

## 快速开始

### 环境要求
- Apple Silicon Mac（M1/M2/M3/M4）或单张 NVIDIA GPU
- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

```bash
# 1. 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 安装依赖
uv sync

# 3. 下载数据并训练 tokenizer（一次性，约 2 分钟）
uv run prepare.py

# 4. 手动跑一次训练（约 5 分钟）
uv run train.py
```

## 启动 Autonomous Research

在 Cursor / Claude / 其他 coding agent 中打开本仓库，提示类似：

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

Agent 会按 `program.md` 完成 setup 并进入实验循环。

## 实验循环流程

1. 修改 `train.py`（架构、超参、优化器等）
2. `git commit`
3. 运行：`uv run train.py > run.log 2>&1`
4. 读取结果：`grep "^val_bpb:\|^peak_vram_mb:" run.log`
5. 记录到 `results.tsv`
6. val_bpb 变好 → 保留 commit；否则 `git reset` 回退
7. 无限循环，直到人工停止

## 核心文件

| 文件        | 角色                                      |
|-------------|-------------------------------------------|
| `prepare.py` | 固定逻辑：数据、tokenizer、评估。**不可改** |
| `train.py`   | 模型与训练。**Agent 唯一可修改的文件**      |
| `program.md` | Agent 指令与约束。**由人编写**             |

## 关键设计

- **固定 5 分钟训练**：每轮训练时间一致，便于比较
- **单一指标**：val_bpb
- **平台**：本 fork 支持 macOS（MPS）和 CPU，保留 NVIDIA GPU 支持

## 训练时终端输出说明

运行 `uv run train.py` 时，前几行是环境与模型摘要，随后是单行刷新的训练进度。

### 环境与硬件

| 输出 | 含义 |
|------|------|
| **MPS (Metal Performance Shaders)** | Apple 在 Metal 上的 GPU 加速；在 Apple Silicon 上由 PyTorch 用 GPU 训练。 |

### 模型配置（`Model config` 字典）

| 字段 | 含义 |
|------|------|
| **sequence_len** | 最大上下文长度（与 `prepare.py` 中 `MAX_SEQ_LEN` 一致，默认 2048）。 |
| **vocab_size** | 词表大小（与 tokenizer 一致，当前示例 8192）。 |
| **n_layer** | Transformer 层数。 |
| **n_head** | 注意力 Query 的头数。 |
| **n_kv_head** | K/V 的头数；小于 `n_head` 时为 GQA（分组查询注意力）；相等时即标准多头。 |
| **n_embd** | 隐藏维度（模型宽度）。 |
| **window_pattern** | 滑动窗口模式：`L` 为整段上下文，`S` 为半长；由 `train.py` 中 `WINDOW_PATTERN` 设置。 |

### 参数统计（Parameter counts）

| 名称 | 含义 |
|------|------|
| **wte** | Word Token Embedding：输入 token → 向量。 |
| **value_embeds** | ResFormer 式 value embedding：在部分层把 token 信息混入 attention 的 value。 |
| **lm_head** | 语言模型头：隐藏状态 → 词表 logits。 |
| **transformer_matrices** | 各 block 内矩阵权重（Q/K/V、投影、MLP 等）。 |
| **scalars** | 标量参数（如每层的 `resid_lambdas`、`x0_lambdas`）。 |
| **total** | 总参数量。 |

### 训练超参与吞吐

| 输出 | 含义 |
|------|------|
| **Estimated FLOPs per token** | 每个 token 前向 + 反向的估算浮点运算量（用于粗算算力需求）。 |
| **Scaling AdamW LRs by 1/sqrt(n_embd/768)** | 以 768 维为参考，按模型宽度缩放 AdamW 组学习率，使不同宽度下更可比。 |
| **Time budget** | 训练时长上限，来自 `prepare.py` 的 `TIME_BUDGET`（默认 300 秒）。 |
| **Gradient accumulation steps** | 梯度累积步数：`TOTAL_BATCH_SIZE / (DEVICE_BATCH_SIZE × MAX_SEQ_LEN)`；多步累积后再 `optimizer.step()`，等效更大 batch。 |

### 单行日志字段（`step ... | loss ...`）

| 字段 | 含义 |
|------|------|
| **step** | 优化步数（每次完整反向 + 更新计 1 步）。 |
| **百分比** | 已用训练时间占 `TIME_BUDGET` 的比例。 |
| **loss** | 训练交叉熵损失的 EMA 平滑值（去偏后）。 |
| **lrm** | 学习率乘数（warmup / warmdown 调度，`train.py` 中 `get_lr_multiplier`）。 |
| **dt** | 该步 wall-clock 耗时（毫秒）。 |
| **tok/sec** | 吞吐量：`TOTAL_BATCH_SIZE / dt`（每步处理的 token 数除以该步时间）。 |
| **mfu** | Model FLOPs Utilization：相对 **NVIDIA H100 BF16 理论峰值** 的利用率；在 Mac MPS 上数值通常很低，仅作跨平台粗对比参考。 |
| **epoch** | 当前数据遍历轮次。 |
| **remaining** | 距离 `TIME_BUDGET` 结束的估算剩余秒数。 |

### 训练结束后的摘要行

日志末尾常见 `val_bpb`、`training_seconds`、`mfu_percent`、`total_tokens_M` 等，含义见上文 **评估指标** 与 **mfu** 说明。
