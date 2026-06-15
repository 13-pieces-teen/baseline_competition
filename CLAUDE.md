# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> 本项目所有注释、文档字符串和日志输出均使用**中文**。这是不可更改的项目规范——修改或新增代码时必须保持中文注释，不要英文化现有注释。

更完整的背景见 [AGENTS.md](AGENTS.md)（面向 Agent 的项目说明）和 [framework/BASELINE.md](framework/BASELINE.md)（Baseline 方案详解）。本文件只记录最常用、且需要跨多个文件才能理解的内容。

## 项目是什么

一个**端到端自主科研 Agent 框架**，面向「稀疏反馈下的自动化实验控制」竞赛（赛题三）。Agent 在零人工干预下完成四阶段闭环：**文献解析 → 瓶颈诊断 → 代码设计 → 实验验证**，并自动打包提交。系统覆盖两个子任务：

- **Task 1（分类）**：GNN 图节点分类（GCN / GraphSAGE / GAT），数据 `framework/data/cls_data/A1.npz`
- **Task 2（推荐）**：序列 Top-10 推荐（GRU4Rec / SASRec），数据目录 `framework/data/rec_data/`

## 常用命令

环境：系统 Python（已验证 3.12）。**仓库内没有 `.venv` 目录**（AGENTS.md 的描述已过时），直接用系统解释器即可。如需安装依赖：`pip install -r framework/requirements.txt`。

所有命令从 `framework/` 目录运行，以保证相对数据路径正确：

```bash
cd framework

# —— 运行完整 Agent 闭环 ——
python main.py --task 1 --task 2 --budget 10        # 两个任务，每任务 10 轮预算
python main.py --task 1 --budget 5 --device cpu     # 仅 Task 1
python main.py --config config.yaml                 # 从 YAML 读取配置
python main.py --resume ./output/task1/research_memory.json  # 断点续跑

# —— 直接运行训练（绕过 Agent，用于调试模型代码）——
python code/train.py --task task1 --data_path data/cls_data/A1.npz \
    --model_type sage --hidden_dim 128 --num_layers 2 --lr 0.01 \
    --epochs 200 --output_dir ./output/task1

python code/train.py --task task2 --data_path data/rec_data \
    --model_type gru4rec --embedding_dim 64 --hidden_dim 128 \
    --lr 0.001 --epochs 30 --output_dir ./output/task2

# —— 直接运行推理（生成提交 CSV）——
python code/infer.py --task task1 --data_path data/cls_data/A1.npz \
    --checkpoint ./output/task1/best_model.pt --output_path A1.csv
python code/infer.py --task task2 --data_path data/rec_data \
    --checkpoint ./output/task2/best_model.pt --output_path A2.csv --topk 10
```

`train.py` / `infer.py` 的 `--task` 取值是字符串 `task1` / `task2`（注意与 `main.py` 的整数 `--task 1` 不同）。

### 测试

**项目无自动化测试套件**（无 pytest/unittest）。验证依赖三层：① `agent/tools.py::_validate_code` 用 `ast.parse` 做语法检查；② `DesignPhase._run_smoke_test` 跑模型前向传播；③ 端到端运行 `main.py` 或 `code/train.py`。若要加测试，约定放在 `framework/tests/`。

## 架构要点（需跨文件理解的部分）

代码分两层，**修改时务必区分**：

- **`framework/agent/`** — Agent 系统本身（编排、LLM、记忆、工具）。改动需谨慎。
- **`framework/code/`** — 被 Agent 训练/推理与自主改写的模型代码（`models.py` / `datasets.py` / `train.py` / `infer.py` / `utils.py`）。这是「可自由迭代」区域。

### 四阶段闭环

`ResearchOrchestrator`（[framework/agent/orchestrator.py](framework/agent/orchestrator.py)）对每个任务驱动一次 `LiteraturePhase`（只跑一次），然后循环 `Diagnosis → Design → Experiment` 直到决策为 STOP 或预算耗尽。四个 Phase 都实现在 [framework/agent/phases.py](framework/agent/phases.py)：

1. **Literature**：读 README、探查数据（npz/csv）、审查现有代码 → LLM 综合分析
2. **Diagnosis**：读历史实验记录 → LLM 识别瓶颈、提出 1–3 个可验证假设
3. **Design**：LLM 生成代码/超参修改 → AST 语法验证 → Smoke Test → 写 `config_update.json`
4. **Experiment**：`subprocess` 跑 `train.py` → 解析 `metrics.json` → LLM 决策 `CONTINUE / PIVOT / STOP` → 训练成功后自动调用 `infer.py` 生成 `A{N}.csv`

### 关键机制

- **配置**：`dataclasses` + YAML，命令行可覆盖。`SystemConfig / LLMConfig / ResearchConfig / TaskConfig` 定义在 [framework/agent/config.py](framework/agent/config.py)。`main.py::build_config` 负责把 CLI 参数、YAML、默认值合并，并按 `--task` 过滤任务。
- **参数名映射**：`TaskConfig` 的属性名与 `train.py` 的 CLI 参数名**不一致**，由 `ExperimentPhase._get_task_config_params()`（phases.py:1545 附近）映射，例如 `early_stop → patience`、`max_seq_len → max_len`。新增超参时两边都要对上。
- **记忆系统**：`ResearchMemory` / `ExperimentRecord`（[framework/agent/memory.py](framework/agent/memory.py)）把每轮实验序列化为 `./output/task{N}/research_memory.json`，支持 `--resume`。
- **LLM 客户端**：`LLMClient`（[framework/agent/llm_client.py](framework/agent/llm_client.py)）走 OpenAI 兼容 API，密钥优先读环境变量 `LLM_API_KEY` / `LLM_BASE_URL`。
- **Mock 回退**：当 LLM / 记忆 / 工具模块不可用时，编排器自动创建 Mock 对象，保证流程不中断。
- **任务目录隔离**：每个任务独立输出到 `./output/task{N}/`，避免 `best_model.pt` 互相覆盖；最终产物汇总到 `./output/submission/`（`A1.csv` / `A2.csv` / `trajectory*.json` / `submission.zip`）。

## 提交格式

- `A1.csv`：表头 `test_idx,label`，label 为整数类别
- `A2.csv`：表头 `uid,prediction`，prediction 为逗号分隔的 10 个 item id

## 注意事项

- **不要提交密钥**：[framework/config.yaml](framework/config.yaml) 当前内联了一个 LLM API key/base_url。优先用环境变量传入，避免把密钥写进版本控制。
- `torch.load(..., weights_only=False)` 是为兼容旧检查点而刻意为之，不要随意改。
- `agent/tools.py::_shell_exec` 使用 `subprocess.run(shell=True)`，Agent 生成的命令需校验，防止注入。
