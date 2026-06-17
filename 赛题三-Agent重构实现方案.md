# 赛题三 自主科研 Agent — 详细实现方案

> 本文档把已确定的打法（见记忆 `strategy-direction` / `competition-constraints` / `task2-rec-empirical-finding`）落成可执行的工程方案。
> 读者：实现者。所有代码注释、日志、文档保持**中文**（项目规范）。
> 文中 `文件:行号` 基于 2026-06 当前代码，行号可能随改动漂移，以函数名为准。

---

## 0. 一句话目标

构建"**确定性强基线地板 + Agent 控制层**"两层系统：地板保证每个数据集都有一份合法、高质量的提交；控制层通过多轮实验持续逼近最优，并产出可证明实验控制能力的 `trajectory_B*.json`。**核心认知：模型不是瓶颈，经验沉淀（memory）+ 兜底 + 反馈利用才是。**

评分：`Score_final = 0.5×Accuracy(Task1) + 0.5×NDCG@10(Task2)`。

### 0.1 关键前提：2h 约束只在"官方复现"环节生效，探索阶段无时间锁

| 环节 | 在哪跑 | 平台看到 | 2h 是否强制 |
|------|--------|----------|-------------|
| A 榜在线评测 | **自己机器** | 只上传 `prediction.zip`（CSV） | ❌ 测不到 |
| B 榜在线评测 | **自己机器** | 上传 CSV + `trajectory_B*.json` | ❌ 测不到 |
| 阶段三·复现 | **官方规定环境** | 跑提交的完整代码 | ✅ **真正强制** |

因此系统分两种运行模式（详见 §5.1）：

- **explore 模式（默认，无时间锁）**：自己机器上自由探索，停止条件是**收敛**（连续 N 轮无提升）+ 宽松 `max_iterations` 安全上限。目标是把经验沉淀进**持久化 memory**、找最强配置、出最好 CSV。可长时间/通宵运行。
- **reproduce 模式（≤2h）**：官方复现路径。不重新探索，而是**加载 explore 沉淀的 priors/champion**，只做"重训 champion + 推理"。C&S/重复+热门秒级，轻量 GNN 分钟级，2h 绰绰有余。

> ⚠️ **复现红线**：最终依赖、要拿去复现的 champion 本身必须能在 2h 内重训+推理完成。A 榜刷分时哪怕用 3h 训出的模型，其 CSV 也能拿分，但进不了阶段三复现。故需**区分"最佳 A 榜 CSV"与"最佳可复现 champion"**，并为每个 champion 记录 `rebuild_seconds` 作护栏（按实测，我们realistically会用的方案全部 ≪ 2h，此红线很少卡到）。

### 0.2 数据画像（实测，A 榜）

**Task1 分类 — 实测 `A1.npz`：**
- 13,752 节点 / 767 特征 / 10 类；27,995 条**有向边**（无自环，邻接**非对称**=有向图），无向去重 27,597 条
- **孤立节点 2,792（20.3%）**；平均无向度 4.01，**中位度仅 2**，最大 326
- **同质性 0.79**（17,533 条两端有标签的边上统计；强同质=邻居大概率同类）
- **测试节点 25.5%（702/2751）无任何训练集邻居**
- 训练类别**极不平衡**：最大类 4127 vs 最小类 233（**17.7×**）
- B 榜：7,650 / 745 / 8 类（同分布族，规模更小）
- → **推论**：~1/5 孤立 + 1/4 测试无训练邻居 ⇒ **必须有特征分类器兜底**（纯图方法对这批节点无能为力）；0.79 同质 ⇒ 连通节点靠图传播/C&S 强力涨分；17.7× 不平衡 ⇒ 验证须分层、关注少数类。

**Task2 推荐 — 实测 `rec_data`（两路独立测量一致）：**
- 50,000 用户（40,000 训练 / 10,000 测试）/ 2,156 item（B 榜 14,065）
- **目标 item 仅 235 个**；全局热门 Top10 覆盖 **56.2%**、Top50 覆盖 **90.5%**
- **测试序列中位数仅 3；空序列测试用户 3,515（35.2%）**；**56% 目标是用户已点过的 item**
- → **推论**：头部极集中 + 短/空序列 ⇒ **重复消费 + 分群热门兜底是主力**，神经序列模型难超启发式。

---

## 1. 总体架构

```
┌──────────── Controller（确定性主控，新增/重构 orchestrator）─────────────┐
│  运行模式 explore(默认,无时间锁) / reproduce(≤2h) + 收敛/规则停止          │
│  阶段0 先验兜底 → 阶段1 广探 → 阶段2 Optuna精调 → 阶段3 定稿/集成 → 阶段4 推理+打包 │
└──┬──────────────┬───────────────┬────────────────┬────────────────┬──────┘
   ▼              ▼               ▼                ▼                ▼
 工具/执行器   LLM·Planner   LLM·Diagnostician  LLM·Critic      LLM·Reflector
 (train/infer/  阶段计划      读结构化历史→       实验前红队       实验后结构化
  hpo/baselines)             假设+搜索空间        检查           反思+禁忌
   └──────────── 持久化共享记忆 ResearchMemory + priors.json（跨会话/跨榜追加）────────┘
```

**关键不变量（任何改动都不能破坏）：**
1. **模式分离**：explore 模式无时间锁、按收敛停止；reproduce 模式 ≤2h/任务、为推理+打包硬留安全垫（≥430s）。二者共用同一份持久化 memory。
2. **绝不空提交**：阶段0 完成即落盘一份合法 `A{N}.csv`；后续只在"严格更优"时覆盖（沿用现有 champion 机制）。
3. **经验持久化**：memory/priors 跨多次运行、跨 A→B 持续追加，是系统的核心资产，也是 reproduce 模式快速收敛的依据。
4. **可复现**：固定随机种子；预测器轻量（≤1GB，纯 PyTorch+scipy+sklearn）；不依赖本地大 LLM；依赖的 champion 可在 2h 内重建。
5. **提交合法**：格式 / id 合法性 / 去重 / 行数对齐 在落盘前统一校验。

---

## 2. 现状关键事实与必须修复的隐患（基于实际代码审查）

| # | 隐患 | 位置 | 影响 | 处置 |
|---|------|------|------|------|
| H1 | `time_limit` 默认 3600s，且是**全局**（`self.start_time` 在 orchestrator 初始化时设一次，`_check_time_limit` 比对全局耗时）| `orchestrator.py:72,507-519` | 全局计时与"每数据集独立预算"不符；且 explore 阶段不应有时间锁 | **explore 模式关闭时间锁**（默认）；**reproduce 模式**改为每任务独立 deadline（6600s）|
| H2 | 主预算是"轮数"`budget=10` | `orchestrator.py:416-420` | 轮数不是好停止信号 | explore 主停止改**收敛式**（连续无提升）+ `max_iterations` 安全上限；reproduce 用墙钟 |
| H3 | train 子进程 `timeout=3600` 写死 | `phases.py:1911-1913` | explore 下不应硬杀；reproduce 下需感知剩余时间 | explore：超时设很大/可关；reproduce：`min(剩余-推理垫, 阶段上限)` + train.py 内 `--time_budget` |
| H4 | **Task2 推理排除历史交互 item**（`scores[...,idx-1]=-1e10`）| `infer.py:431-435`（v2）, `train.py:464-469`（验证）| 实测 **56% 的 target 是用户已点过的 item**，排除=自废武功 | 推荐主力改"重复消费+热门"启发式；神经路径**不排除**历史 item |
| H5 | Task2 冷启动空序列→全 0→近随机 | `infer.py:407-416`, `datasets.py:282-296` | 测试用户 **35% 空序列**，全随机严重失分 | 空/极短序列回退（同群）热门兜底 |
| H6 | Task2 默认 `loss=bpr`、`neg_samples=1` | `train.py:110,325-329` | 小候选集（2156/14065）上次优 | 若用神经模型默认改 `ce`（全 softmax 完全可行）|
| H7 | `_get_primary_score` 用优先级列表（`acc` 在前，**无 `val_ndcg`**），否则对所有数值求均值 | `memory.py:214-222` | Task2 实际指标键是 `val_ndcg`，会落到 `val_mrr` 或被 `duration` 污染的均值 | 改为按 task_id 取唯一主指标（task1=`val_acc`，task2=`val_ndcg`）|
| H8 | `GraphDataset` 无对称化/无自环 | `datasets.py:27-92` | 有向/稀疏图下测试节点收不到信息 | 预处理增强：`A+Aᵀ`、加自环、归一化（已有 `normalize_adj`）|
| H9 | `infer_task2`（v1）残留 bug（引用不存在的 `group['item_id']`）| `infer.py:221-358` | 未被调用（main 用 v2），但是定时炸弹 | 删除或显式标注废弃 |
| H10 | `_save_trajectory` 字段太薄（round/config/metrics/feedback/duration）| `orchestrator.py:760-800` | 体现不出"反馈→决策"因果链，B 榜复审吃亏 | 按 §5.5 schema 重写 |

> **已具备、可直接复用的好东西**：`train.py` 已支持 `--stratified_split` / `--normalize` / `--loss_type ce` / `--val_ratio`；`utils.stratified_split` 已存在；champion 机制（`phases.py:_archive_and_promote`，`champion.json`）已能防止劣质结果覆盖最优——保留。

---

## 3. 工作分解（里程碑）

每个里程碑可独立交付、独立验证。**强烈建议严格按 M0→M4 顺序**，M0 完成后系统已可拿到有竞争力的分数。

| 里程碑 | 目标 | 主要产出 | 验收标准 |
|--------|------|----------|----------|
| **M0 安全地板** | 两个确定性强基线端到端跑通 | `code/baselines_cls.py`、`code/baselines_rec.py`、能直接生成合法 `A1.csv`/`A2.csv` | 本地留一/验证分数达到下界（见 §4）；提交格式校验通过；CPU 几分钟内完成 |
| **M1 墙钟阶段机** | 控制层从轮数预算转墙钟预算 | Controller 改造、`--time_budget`、剩余时间感知超时、规则优先停止 | dry-run 模拟超时不丢提交；每任务独立 deadline 生效 |
| **M2 LLM+Optuna 混合** | 连续超参交 Optuna，离散/架构交 LLM | `agent/hpo.py`、search_space 协议、trial 写回 memory | Optuna 在低保真目标上跑通，best_params 回流；memory 标注 `source` |
| **M3 记忆/反思/日志** | 记忆扩字段、结构化反思、新 trajectory | `ExperimentRecord` 扩展、`_get_primary_score` 修复、新 `_save_trajectory` | trajectory 含 feedback.source/hypothesis/reflection/stop_reason；真实落盘 |
| **M4 迁移/集成/打磨** | A→B 先验迁移、集成、Critic | `priors.json`、集成推理、Critic 角色 | B 榜 warm-start 生效；集成不劣于单模型；端到端在 2h 内稳定 |

---

## 4. 预测器层详细设计（`framework/code/`）

### 4.1 Task1 — 图节点分类强基线（C&S）

**新增文件 `code/baselines_cls.py`**，提供不依赖 LLM、秒级的强基线。

**预处理（关键，H8）：**
```
1. 读 CSR adj/features（GraphDataset.load 已有）
2. 对称化:        A = A + Aᵀ
3. 加自环:        A = A + I
4. 归一化:        Â = D^{-1/2}(A) D^{-1/2}   （symmetric，utils.normalize_adj 已有）
5. 特征行归一化:  X = rownorm(X)            （datasets.preprocess_features 已有）
6. （可选）SVD:   X' = TruncatedSVD(X, 128~256)   在全图(train+test)上 fit，sklearn 已装
```

**主力算法 = Correct & Smooth（Huang et al., ICLR 2021）：**
```
基模型 base ∈ {Linear/MLP on X, 或浅层 GCN}：在 train_idx 上训练，输出全图 soft 概率 P (N×C)
Correct 步:  用训练节点残差 E = (Y_onehot - P)[train]，沿图传播 E 修正 P
Smooth 步:   把修正后的标签分布沿图做标签传播 (LP):  Z ← αÂZ + (1-α)Z₀，迭代 ~50 次
最终预测:    argmax(Z[test_idx])
```
- **务必同时跑"只 Smooth（去掉 Correct）"作对照**，取验证 Acc 更高者（低标签率下 Correct 可能掉点；本任务标签率 ~80% 通常 Correct 有效）。
- **统一收尾**：任何模型（含现有 GNN）出 logits 后都过一次 C&S 平滑再 argmax（OGB 廉价涨分手段）。

**特征侧兜底（针对实测 20.3% 孤立 + 25.5% 无训练邻居节点）：** 单独训练一个**纯特征分类器**（Logistic / MLP，或 sklearn `HistGradientBoostingClassifier`，**均无新依赖**），为图上"收不到信息"的节点提供预测。最终预测 = **特征模型概率（基）→ C&S 平滑 → argmax**（孤立节点无邻居，C&S 自动保留其基模型预测）。

> ⚠️ **M0-2 实测结论（已落地）**：本数据**节点特征近乎无效**——normLR / rawLR / SVD+LR / GBDT 的验证 Acc 全部 ≈ 多数类先验 0.375（rawLR 甚至 0.325）。即 Task1 是**纯图结构问题**，特征模型对孤立节点只能给"多数类先验"（已是最优可得），`feat_prop`（SGC 传播特征）也不涨分 → 默认关。C&S 把同质性 0.79 的图信号变现到 **Val Acc 0.7624**，是唯一有效杠杆。

**集成（explore 阶段做，复现保留轻量版）：** `特征模型`、`MLP+C&S`、`SGC+C&S`、`GCN/SAGE+C&S` 对 **softmax 概率**加权平均（权重按各自验证 Acc），落盘前再 argmax。

**内部验证（H8 配套，按实测设计）：** 默认开 `--stratified_split`（应对 17.7× 类别不平衡）分层留出 15~20%；**额外构造两个 test-like 子集单独看 Acc**——① 低度数节点子集；② **无训练邻居节点子集**（占测试 25.5%，最接近真实测试难度，是选模型的关键参考）。固定 `--seed`，多 seed 取均值降方差。

**接口约定：**
- 训练：`baselines_cls.py` 可作为 `train.py` 的一个 `--model_type cs`（或独立脚本），产出 `best_model.pt`（保存全图 soft 概率矩阵 + 配置）+ `metrics.json`（含 `val_acc`）。
- 推理：`infer_task1` 读概率 →（可选 C&S）→ `argmax(test_idx)` → 写 `A1.csv`（表头 `test_idx,label`，顺序对齐 sample_submission）。

### 4.2 Task2 — 序列推荐强基线（重复消费 + 热门兜底）

> 实测留一法结论（见记忆 `task2-rec-empirical-finding`）：**"频次加权重复消费 + 全局热门兜底" ≈ 0.471 NDCG@10，碾压 EASE(0.270) 与神经模型。** 这是 Task2 的主力，不是备选。

**新增文件 `code/baselines_rec.py`**，纯 numpy/Counter，不依赖 GPU。

**算法（逐用户生成 Top-10）：**
```
预计算（全 train.csv）:
  global_pop = 按 target_iid 频次排序的 item 列表        # 全局热门（注意用 target 频次，不是点击频次）
  group_pop[g] = 按 u_cat 组合分群后各群的 target 热门   # 可选，处理空序列用户

逐用户 u:
  hist = 解析 item_seq_dedup / item_seq_counts          # 用户历史点击 + 次数
  rec = []
  # 1) 重复消费优先：用户点过的 item 按 (出现次数, 最近性) 降序
  rec += sort_by_freq_recency(hist)
  # 2) （可选）同群热门：group_pop[group_of(u)]
  # 3) 全局热门兜底
  rec += global_pop
  rec = 去重(rec)，截断到 10，全部映射回合法 iid（item.csv 候选集内）
  若不足 10 → 继续用 global_pop 补满
```

**关键工程点：**
- **去重**；**只输出 `item.csv` 内的合法 iid**；**补满 10 个**；空序列用户直接走（同群/全局）热门。
- 输出 `A2.csv`：表头 `uid,prediction`，`prediction` 为 10 个逗号分隔 iid，**uid 顺序/行数严格对齐官方 test.csv**。

**内部验证（本地估 NDCG@10）：**
```
对 train.csv 每个用户：把历史截短到最近 ~3 个去重 item（模拟测试分布，测试序列中位数=3）
ground truth = 该用户 target_iid
按上面算法生成 Top-10，算 NDCG@10，全量取平均
```
固定种子；分钟级完成。**注意**：留一法含"target 本身出现在历史"的乐观偏置，线上会回落，但方法间相对优劣稳健——用它选方案/调权重，不要当线上分。

**用户分群 + 多路融合（explore 候选，需验证 gate）：** 按序列长度分群差异化——空序列(35.2%)→全局/分群热门；短序列→重复消费 +（item 类别条件热门、最近 item→target 转移）；长序列→序列模型分数作为**一路特征**而非唯一排序。多路（全局热门 + 分群热门 + 重复 + 转移 + 共现 + 序列模型）用验证集 **TPE 搜权重**融合。**诚实校准（基于本项目实测）**：在"重复+热门"之上再叠加 Markov 转移/共现/EASE，留一法显示**几乎不涨分、EASE 甚至掉分**；故"重复+热门"是**已验证地板**，其余路线一律作为 explore 候选、由验证集决定去留，预期是锦上添花而非主力——**不要先验地把分数押在复杂融合上**。

**神经模型（可选融合，非主力）：** 若纳入 GRU4Rec/SASRec，必须：① `--loss_type ce`（全 softmax）；② 推理**不排除历史 item**（撤销 H4 的 `-1e10`）；③ 仅作为多路召回的一路弱信号，与"重复+热门"做确定性优先级拼接或加权，不做复杂 LTR。

**接口约定：** 为兼容现有 Agent 框架"训练产物"假设，`baselines_rec.py` 可挂成 `--model_type popseq`：train 阶段把 `global_pop` / `group_pop` 表序列化进 `best_model.pt`（几乎不耗时），infer 阶段纯计数生成 `A2.csv`。

---

## 5. 控制层详细设计（`framework/agent/`）

### 5.0 模块分解与核心立场

把现有四阶段重构为 6 个职责清晰的模块（**多 Agent 只负责"想"和"审"，训练进程严格串行**——禁并行约束下不开多训练进程）：

| 模块 | 职责 | 对应现有 |
|------|------|----------|
| **DataProfiler** | 新数据自动画像：类别分布/图同质性/孤立比例/序列长度/热门集中度/冷启动比例 → 结构化 profile（喂 Planner、写入 memory）| 扩 LiteraturePhase._inspect_data |
| **StrategyPlanner** | 据 profile **从固定策略库选实验** + 参数化配置 | 重构 Diagnosis+Design |
| **ExperimentRunner** | 串行跑训练/推理，记录命令/耗时/指标/产物路径 | ExperimentPhase |
| **MemoryRetriever** | 按任务/数据特征/模型/失败原因检索历史经验作先验（即 §5.3 的 RAG）| 新增 |
| **Critic** | 判断提升是否可信（过拟合单一验证集？值得继续烧时间？）| 新增 |
| **SubmissionManager** | A1/A2 产物、格式校验、打包、trajectory | 扩 orchestrator._finalize |

**核心立场（呼应出题人"不要迷信 LLM"）：** LLM 的作用是**从受控的策略/动作库里做离散选择 + 给出参数化配置**，**不是自由生成/改写模型代码**。理由：① 更稳、更可审计、更省预算；② baseline 的"Design 阶段让 LLM 写代码"是主要脆弱点（语法/语义错、回滚弱）。自由代码生成只在 explore 末期、库内策略全部收敛后，作为"探索新架构"的边缘手段，且必经 AST + smoke 校验。§1 图中的 LLM 角色（Planner/Diagnostician/Critic/Reflector）即落在 StrategyPlanner / Critic 等模块内。

### 5.1 双运行模式：explore（默认）/ reproduce（重构 orchestrator，M1）

控制层有两种模式，由 `run_mode` 配置切换；**二者共用同一份持久化 memory**。

```python
# run_task 入口
def run_task(self, task_id):
    self.run_stage0_baseline(task_id)              # 两模式都先落保底提交（绝不空提交）
    while not self._should_stop(task_id):          # 停止条件按模式不同
        diag = Diagnosis(...); design = Design(...)        # LLM 角色（读持久 memory）
        if self.in_hpo_phase(): design = self.hpo.suggest(...)   # 交 Optuna
        exp = Experiment(...).run(iteration)
        self.memory.add(...); self.memory.persist()    # 每轮持久化追加
        self.reflect(...)
    return self.finalize(task_id)                  # champion → submission
```

#### explore 模式（默认，A/B 榜自己机器上跑）

- **无时间锁**。停止条件 `_should_stop`：
  ```
  S1  连续 no_improve_patience 轮无提升（默认 5~8）          → STOP（收敛）
  S2  iteration >= max_iterations（安全上限，默认 30~50）   → STOP
  S3  （可选）Critic 确认无明显未探索方向                    → STOP（探索完整）
  时间锁默认关闭；enable_time_budget=true 时才叠加 reproduce 的墙钟规则。
  ```
- 训练子进程超时设很大（或仅设一个防挂死的宽松上限，如 2h），**不因时间而保守**。
- 每轮把配置/指标/反思/失败模式**持久化追加**进 memory（跨会话、跨 A→B）。
- 探索可"奢侈"：多种子、完整 CV、更大 Optuna 预算、甚至跑神经模型——**确认其"输"本身就是有价值的 memory**（这些在 reproduce 里照样砍）。
- 产出：① 最佳 A 榜 CSV（可来自任意配置/集成）；② **可复现 champion**（单模型/小集成，记录 `rebuild_seconds ≤ 7200`）；③ 持久 memory + `priors.json`。

#### reproduce 模式（阶段三官方复现，≤2h/任务）

- **不重新探索**：加载 `priors.json` 选定的 champion 配置 → 重训 + 推理。
- 仍保留墙钟安全机制（万一某 champion 偏大）：

  | 阶段 | 约 (T=6600s) | 内容 |
  |------|-----:|------|
  | 0 画像+检索 priors | 180s | DataProfiler 画像 + 取 A 榜经验，选定 champion 策略 + 落地板兜底 CSV |
  | 1 快速探测 | 1500s | 小 epoch 在 B 榜数据上确认/微调 champion（B 榜与 A 分布不同，需轻量适配，**非从零探索**）|
  | 2 主力训练 | 4000s | champion 全量重训（+ 可选小集成）|
  | 3 融合+后处理+推理 | 600s | C&S 平滑/多路融合 → 生成 CSV + 格式校验 |
  | 4 失败恢复预留 | 320s | 任一步失败即回退到地板/上一稳定产物 |

  > 复现不是"从零重新探索"，而是"用 A 榜沉淀的 priors 把搜索压缩成一次快速适配+主训"。这也是为什么 explore 阶段的持久 memory/priors 是复现能塞进 2h 的前提。

  ```python
  RESERVE_FOR_INFER = 600
  timeout = max(60, self.remaining() - RESERVE_FOR_INFER)
  subprocess.run([... "--time_budget", str(int(timeout-15)) ...], timeout=timeout)
  # train.py epoch 循环内：if args.time_budget and elapsed>budget: 保存当前最优并 break
  ```

> **实现提示**：先把 `_check_time_limit` 改成"explore 直接返回 False（不限时）；reproduce 用每任务独立 deadline"，即同时修掉 H1/H2/H3，且默认行为就是用户要的自由探索。

### 5.2 LLM + Optuna 混合 HPO（新增 `agent/hpo.py`，M2）

**依赖：** `pip install optuna`（当前 `.venv` 未安装；仅几 MB，不影响 ≤1GB）。写进 `framework/requirements.txt`。

**分工：**

| 决策 | 交给 | 理由 |
|------|------|------|
| 模型架构（cs/sgc/appnp/gcn/sage；popseq/gru4rec）| **LLM** | 离散、少量、需领域常识 |
| 特征工程方向（SVD 维度、归一化方式、是否加自环）| **LLM** | 需结合数据洞察 |
| PIVOT/STOP/跳出局部最优 | **LLM + 规则双保险** | 规则优先 |
| `lr / hidden_dim / dropout / weight_decay / num_layers / embedding_dim` | **Optuna(TPE)** | 连续/有序，BO 远胜 LLM 瞎猜 |

**接口：**
```python
# agent/hpo.py（~100 行）
import optuna
def run_hpo(objective_fn, search_space, n_trials, time_budget, seed=42):
    study = optuna.create_study(direction="maximize",
              sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective_fn, n_trials=n_trials, timeout=time_budget)
    return study.best_params, study.trials_dataframe()
```
- `objective_fn(trial)` 内部：从 `search_space` 取参 → 调 `train.py`（**低保真**：小 epoch/子采样）→ 返回 `val` 主指标。
- LLM 在阶段1 末输出 `search_space`（哪些超参重要 + 范围），阶段2 交给 `run_hpo`。
- **每个 trial 写回 `ResearchMemory`**，`source="optuna"`、`fidelity="low"`；把 `optuna.importance` 喂回 LLM 指导下一步架构判断（双向回路，复审亮点）。

### 5.3 记忆系统扩展（`agent/memory.py`，M3）

**`ExperimentRecord` 新增字段：**
```python
hypothesis: str = ""          # 本轮验证的假设
hypothesis_result: str = ""   # 验证/证伪/不确定
reflection: str = ""          # Reflexion 式文字反思
avoid: str = ""               # 禁忌（聚合成禁忌清单）
parent_iteration: int = -1    # 从哪个方案派生（树搜索/AIDE：始终从 champion 派生）
delta_vs_parent: float = 0.0
source: str = "llm"           # llm / optuna / prior / baseline
fidelity: str = "low"         # low / mid / high
failure_mode: str = ""        # OOM/超时/不收敛/语法错/退化
cost_seconds: float = 0.0     # 纯训练成本（区别于 duration）
dataset_profile: str = ""     # DataProfiler 画像摘要（支撑跨数据集检索与迁移）
validation_protocol: str = "" # 验证方案（如 stratified + no_neighbor_split），保证经验可比
rebuild_seconds: float = 0.0  # 该配置重训+推理耗时，复现红线护栏（须 ≤7200）
```

**修复 H7（`_get_primary_score`）：**
```python
def _get_primary_score(self, record):
    key = "val_acc" if record.task_id == 1 else "val_ndcg"
    v = record.metrics.get(key)
    if isinstance(v, (int, float)): return v
    # 兼容旧键回退，但绝不对所有数值求均值（会被 duration 污染）
    for alt in (["val_acc","acc"] if record.task_id==1 else ["val_ndcg","ndcg","val_mrr","mrr"]):
        if isinstance(record.metrics.get(alt), (int,float)): return record.metrics[alt]
    return 0.0
```

**"RAG" = 排序裁剪注入（不上向量库）：** MemoryRetriever 在 Planner 决策前从 memory 取 ① top-3 最优配置 ② 所有 `failure_mode` 非空的失败记录（去重）③ 上一轮 `reflection` + 全局禁忌清单 → 拼成 markdown 表注入 prompt。几十条记录全量注入足矣。**知识库 RAG 只放离线内容**——领域方法卡（C&S/EASE/热门等强基线的"何时用/坑在哪"）+ 历史失败案例；**不要让 RAG 变成运行时负担**（不做在线向量检索）。

**跨榜迁移 `priors.json`（M4）：** A 榜跑完存"哪个架构胜出 / 最优超参量级 / 哪些方向无效"（只含经验、不含数据、体积极小）。B 榜阶段0 warm-start：直接用 A 榜最优架构+超参作为首个高保真候选，跳过广探。注意 epoch 数按规模缩放（A:13752 节点 vs B:7650）。

### 5.4 反思 + 禁忌 + Critic（M3/M4）

- **每轮结构化反思**（替换单句 `reason`）：`{what_changed, expected, observed, verdict, next_action, avoid}`。`avoid` 聚合成禁忌清单逐轮注入。
- **Critic 角色（M4，可选高 ROI）**：Design 出配置后、Experiment 执行前，一次 LLM 调用做"是否与历史失败冲突 / 是否值得花预算"红队检查，挡掉浪费性实验。一次调用成本低。
- **避免**：真·多进程多 Agent 协作、向量库、Trace 文字梯度、HTN 规划器（2h 预算下负收益）。

### 5.5 trajectory 日志设计（B 榜复审，M3）

重写 `_save_trajectory`（H10），突出**反馈→决策因果链**：
```json
{
  "task": "B1_classification",
  "meta": {"total_budget_seconds":7200,"wallclock_used_seconds":6840,"n_rounds":9,
           "search_strategy":"prior→LLM选架构→Optuna精调→集成","priors_from":"A1"},
  "rounds": [{
    "round":2,"stage":"hpo_optuna","fidelity":"mid","cost_seconds":88,
    "config":{"model":"cs","base":"mlp","alpha":0.8},
    "feedback":{"source":"internal_val","val_acc":0.804,"delta_vs_best":0.023,
                "signal_interpretation":"训练-验证gap缩小，过拟合假设成立"},
    "decision":{"type":"CONTINUE","hypothesis":"增大正则缩小gap","next_search_space":{}},
    "reflection":{"verdict":"假设成立","avoid_next":"dropout已到上限"}
  }],
  "best":{"round":7,"val_acc":0.831,"config":{}},
  "stop_reason":"连续3轮提升<0.1% 且 剩余墙钟<推理安全垫，主动停止"
}
```
必备字段：`feedback.source`（内部验证 vs 榜单）、`signal_interpretation`/`delta_vs_best`、`decision.hypothesis`+`reflection.verdict`、`stage`/`search_strategy`、`stop_reason`。**真实落盘、禁止补写**（赛题明令）；**不要塞每 epoch loss**。

### 5.6 榜单反馈的利用（A 榜每天 3 次提交也是监督信号）

A 榜每天 3 次提交应**进入 memory**，`feedback.source="leaderboard"`，与内部验证分对照（校准本地验证是否高估/与线上一致）。

**若平台只显示加权总分（不分别给 Acc / NDCG）**，用提交拆解贡献（把 3 次/天变成有效监督）：
- 提交 A：固定 A2，仅换更优 A1 → 总分变化 ≈ 0.5×ΔAcc
- 提交 B：固定 A1，仅换更优 A2 → 总分变化 ≈ 0.5×ΔNDCG
- 提交 C：两者融合最优版
> 若平台已分别显示两任务分（赛题说"分别计算得分"，很可能分项可见），则无需此技巧，直接读分项即可——先看一次实际榜单再决定。

---

## 6. 配置与接口变更

**`config.py · ResearchConfig` 新增：**
```python
run_mode: str = "explore"             # explore（默认，无时间锁）/ reproduce（≤2h）
enable_time_budget: bool = False      # 时间锁总开关，默认关；explore 即使为 true 也仅作防挂死
no_improve_patience: int = 6          # explore 收敛停止：连续无提升轮数
max_iterations: int = 40              # explore 安全上限
per_task_time_budget: int = 6600      # 仅 reproduce 模式生效
reserve_for_infer: int = 600          # reproduce 推理+打包安全垫
enable_hpo: bool = True
baseline_first: bool = True           # 阶段0 先跑确定性强基线（两模式都做）
persist_memory: bool = True           # 跨会话/跨榜持久化追加
priors_path: str = "./output/priors.json"
```
**`config.py · TaskConfig` 新增：** `normalize`、`stratified_split`、`loss_type`、`use_cs`（C&S 开关）等，与 train.py 参数对齐；在 `phases.py:_PARAM_MAPPINGS` 补映射。

**`train.py` 新增 CLI：** `--time_budget`（epoch 内时间检查，explore 下不传即不限）、`--model_type cs/popseq`（新基线）；`--loss_type` 默认改 `ce`（H6）。

**`main.py`：** 新增 `--mode explore|reproduce`（默认 explore）；`--time_limit` 仅在 reproduce 下作每任务预算（保留旧名兼容）。explore 模式下时间相关参数全部忽略。

**依赖：** `requirements.txt` 增 `optuna`。

---

## 7. 复现与提交对齐（赛题硬要求）

**提交格式 checklist（落盘前统一校验）：**
- `A1.csv`：表头 `test_idx,label`；行数=test_idx 数；顺序对齐 sample_submission；label ∈ 合法类别整数。
- `A2.csv`：表头 `uid,prediction`；uid 行数/顺序对齐官方 test.csv；prediction=10 个逗号分隔 iid；去重；iid ∈ item.csv 候选集。
- `prediction.zip`：含 `A1.csv` + `A2.csv`。
- B 榜：另交 `trajectory_B1.json` / `trajectory_B2.json`（≤100MB，真实）。

**复审复现接口（阶段三要求）：** 预测器需有清晰调用接口——分类：指定 `.npz` → 生成分类结果文件；推荐：指定数据目录 → 生成推荐结果文件。`infer.py` 已基本满足，需补：纯基线路径（不依赖 best_model.pt 也能跑）。

**复现约束：** 代码包 ≤1GB；预测器轻量；不依赖本地大 LLM（仅 Qwen API）。

---

## 8. 测试与验收（新增 `framework/tests/`）

**单元：**
- `test_baselines_cls`：C&S 输出形状 (N,C)、概率归一、孤立节点不 NaN。
- `test_baselines_rec`：Top-10 合法（去重、长度=10、iid∈候选集）、空序列回退热门。
- `test_time_budget`：剩余时间感知超时公式边界（剩余<安全垫→立即停）。
- `test_param_mapping`：`_PARAM_MAPPINGS` 双向一致，无非法 `--xxx`。
- `test_submission_format`：A1/A2 校验器对非法输入报错。

**集成：** mock LLM 下 CPU 小预算端到端 dry-run（`per_task_time_budget=120`），断言：① 阶段0 落保底 CSV ② 模拟训练超时不丢提交 ③ 生成 trajectory。

**验收门槛：**
- Task1 本地分层验证 Acc ≥ 强基线下界（C&S 跑通）。
- Task2 本地留一 NDCG@10 ≥ 0.45（"重复+热门"复现实测）。
- 全流程墙钟 < 每任务预算，且必产出合法 `prediction.zip`。

---

## 9. 风险与回退

| 风险 | 回退 |
|------|------|
| LLM API 不可用/超时 | 全程退化到地板（阶段0 提交即最终提交）；现有 Mock 机制保留 |
| 训练超时 | 时间感知超时 + 安全垫 + train.py 内 break 保存 |
| HPO 无收益 | champion 机制保证不劣化；取地板与搜索解的择优 |
| 验证-测试不一致 | Task1 分层+低度子集；Task2 截短历史留一法 |
| 误改 `code/` 致崩溃 | AST 校验 + smoke test（已有）；champion 不被劣质结果覆盖 |

---

## 10. 实施顺序与勾选表

- [x] **M0-1** `code/baselines_rec.py`：重复+热门，端到端出合法 `A2.csv`。**已完成**：诚实留一（含 35% 空序列、无泄漏）NDCG@10 = 0.4078（无分群）/ **0.4251**（u_cat_01 粗分群兜底，默认）。⚠️先前 0.471 是漏掉空序列+分群泄漏的乐观值；真实地板按 ~0.42 预期
- [x] **M0-2** `code/baselines_cls.py`：对称化+自环+对称归一化 + 特征基模型 + C&S。**已完成**：分层验证 C&S Val Acc=**0.7624**（无训练邻居子集 0.508、低度 0.661）。⚠️实测**节点特征近乎无效**（任何特征模型≈多数类先验 0.375），Task1 是纯图结构问题，C&S/标签传播是唯一有效手段，`feat_prop` 默认 0
- [x] **M0-3** `code/make_submission.py`：A1/A2 格式校验 + `prediction.zip` 打包。**A 榜已提交锚定：Task1=0.7521、Task2=0.4298，组合 0.591**，与本地验证高度吻合（验证协议可信）。

**Explore 首轮（手动，本地多seed验证）结果：**
- **Task1：采纳集成** `ENS = 0.7·C&S + 0.3·纯LP`（baselines_cls.py `--post ens` 默认）。多seed配对：**0.7571 vs C&S 0.7518，5/5 seed 全胜**（稳健 +0.005）。已重生成 A1.csv。其余无效：APPNP（特征弱→退化多数类）、随机游走归一化、纯LP 单用、α≥0.9 平滑过度。
- **Task2 首轮：分群/重复排序微调无空间。** u_cat_01 最优；转移/共现路由、recency-only、min_group_size 均无益。

**Explore 第二轮（冲 0.5）：**
- **采纳分数融合**（baselines_rec.py `--scorer fusion` 默认）：`score=100·count+分群热门频次` 替代硬"重复优先"，修掉"历史 item 埋没热门(非重复用户)"问题。无泄漏多seed配对 **+0.0054、5/5 → 0.4308**。
- **关键分解**：测试式短历史下 target∈历史仅 **22.3%**（floor 已达 0.892 近 oracle）；**77.7% 非重复用户 NDCG 仅 0.27 是瓶颈**。
- **冲 0.5 失败尝试**：item-CF 共现路由 0.407↓、转移路由 0.421↓、GRU4Rec(全softmax+bias+无历史屏蔽, held-out) 纯模型 0.32、加 repeat 仅追平 ~0.42 → **经典个性化压不过热门**。
- **到 0.5 的方向**：学习型 conditional popularity（user特征+历史类别 → 预测非重复用户的 target），理论上界(完美路由)≈0.46，待验证。详见记忆 task2-rec-empirical-finding。

**Explore 第三轮（突破，新增 `code/rec_cond_model.py`）：**
- **学习型条件流行度模型**：`logits = Wii·log1p(历史计数) + Wu·user_onehot + bias(log流行度)`，CE 全 softmax，测试式截断增强，不屏蔽历史；推理 score=logits+1·历史计数。
- **held-out 公平评测（trained 35k / eval 5k disjoint）NDCG@10 ≈ 0.474，3 个独立 split 稳健 +0.042~0.048**（floor 0.425 → ~0.47）。训练 18s、全流程 49s，**远在 2h 复现预算内**、模型 <20MB。
- 这是关键突破：GRU4Rec(序列编码)失败但**监督 item-item 映射 + 用户特征 + 流行度先验**成功——它直接学"目标落在哪个热门 item"，在 77.7% 非重复用户上超过纯热门。预计 A 榜 Task2 0.43→~0.47。
- [ ] **M1-1** orchestrator 双模式：explore（默认无时间锁，收敛停止）改造 `_should_stop`/`_check_time_limit`（修 H1/H2）
- [ ] **M1-2** memory 持久化追加（跨会话/跨榜）；reproduce 模式墙钟兜底 + train.py `--time_budget`（修 H3）
- [ ] **M2-1** `agent/hpo.py` + Optuna 接管阶段2，trial 写回 memory
- [ ] **M2-2** LLM 输出 search_space 协议 + importance 回流
- [ ] **M3-1** `ExperimentRecord` 扩字段 + 修 `_get_primary_score`（H7）
- [ ] **M3-2** 结构化反思 + 禁忌清单 + RAG 注入
- [ ] **M3-3** 新 `_save_trajectory`（H10）
- [ ] **M4-1** `priors.json` A→B 迁移
- [ ] **M4-2** 集成推理 + Critic 角色
- [ ] **清理** 删除/标注废弃 `infer_task2` v1（H9）

> **建议起点：M0-1（Task2 地板）**——风险最低、收益最确定，且直接复现 §1 实测结论；随后 M0-2、M0-3 即可拿到一份有竞争力的完整提交。
