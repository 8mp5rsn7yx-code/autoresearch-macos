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
- 默认约 50M 参数，4 层，Muon + AdamW 优化器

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
