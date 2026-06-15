"""
运行摘要与报告生成

本模块把一次完整运行（run）的结果整理并落盘到
``output_summary/run_{timestamp}/`` 目录，产物包括：

  - ``summary_task{N}.json``  每个任务的结构化摘要（机器可读）
  - ``summary_all.json``      全局汇总（所有任务的状态与最佳指标）
  - ``report.md``             人类可读的 Markdown 报告

设计目标：
  1. 把报告生成逻辑从编排器中剥离，编排器只负责调度
  2. 统一指标格式化、Markdown 转义、文献加载等公共逻辑
  3. 输出规范化：固定文件名、UTF-8 编码、一致的小数位

使用示例::

    writer = SummaryWriter(output_dir="./output", run_timestamp="20260615_230253")
    writer.save_task_summary(1, task1_result)
    writer.save_task_summary(2, task2_result)
    writer.save_run_summary({1: task1_result, 2: task2_result}, total_time=2541.3)
"""

import os
import json
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple


# 任务 ID 到中文名称的映射，用于报告标题
TASK_LABELS = {
    1: "图节点分类",
    2: "序列推荐",
}

# 各任务类型的主指标候选键（按优先级排列）
# 报告中以「主要指标」列突出展示，自动从实验指标里挑选第一个命中的键
PRIMARY_METRIC_KEYS = ["val_acc", "val_ndcg", "val_mrr", "val_hit", "acc", "mrr"]


# ---------------------------------------------------------------------------
# 格式化辅助函数（模块级，纯函数，便于测试）
# ---------------------------------------------------------------------------

def format_value(value: Any) -> Optional[str]:
    """
    将单个指标值格式化为字符串。

    - 浮点数保留 4 位小数
    - 布尔值转为「是 / 否」
    - 空列表 / None 返回 None（调用方据此跳过该项）
    - 其余类型转为 str
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        # 历史里很多指标是空列表（如 val_ndcg: []），统一跳过
        return None
    return str(value)


def md_cell(text: Any) -> str:
    """转义 Markdown 表格单元格内容：竖线转义、换行压平、空值占位。"""
    s = str(text).replace("|", "\\|").replace("\n", " ").strip()
    return s or "-"


def truncate(text: Any, limit: int = 80) -> str:
    """按字符数截断文本，超长追加省略号。"""
    s = str(text).strip()
    if len(s) <= limit:
        return s
    return s[:limit].rstrip() + "…"


def clean_bullet(text: Any) -> str:
    """
    清洗文献条目中的 Markdown 残留标记。

    文献解析阶段产生的条目常带有 ``**``、前导 ``-`` / ``*`` 等噪声，
    例如 ``"稀疏性**: 邻接矩阵非常稀疏"``，这里做轻量清理。
    """
    s = str(text).strip()
    s = s.lstrip("*-•· ").strip()
    s = s.replace("**", "")
    return s


def pick_primary_metric(metrics: Dict[str, Any]) -> Optional[Tuple[str, float]]:
    """
    从指标字典中挑选主指标（按 PRIMARY_METRIC_KEYS 优先级）。

    Returns:
        (键名, 浮点值) 或 None（无可用主指标）
    """
    if not metrics:
        return None
    for key in PRIMARY_METRIC_KEYS:
        value = metrics.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return key, float(value)
    return None


# ---------------------------------------------------------------------------
# SummaryWriter 主类
# ---------------------------------------------------------------------------

class SummaryWriter:
    """
    运行摘要写入器。

    每个实例对应一次运行（run），在构造时创建专属的
    ``output_summary/run_{timestamp}/`` 目录，后续所有产物都写入其中。

    职责边界：只负责「整理 + 落盘」，不参与任何调度或训练逻辑。
    """

    def __init__(self, output_dir: str, run_timestamp: Optional[str] = None):
        """
        Args:
            output_dir: 全局输出根目录（如 ``./output``）
            run_timestamp: 运行时间戳（``%Y%m%d_%H%M%S``）；缺省时按当前时间生成
        """
        self.output_dir = output_dir
        self.run_timestamp = run_timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(output_dir, "output_summary", f"run_{self.run_timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)

        # 缓存每个任务整理好的结构化摘要，供全局汇总与报告复用，避免重复读盘
        self._task_summaries: Dict[int, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def save_task_summary(self, task_id: int, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        整理并保存单个任务的结构化摘要到 ``summary_task{N}.json``。

        Args:
            task_id: 任务 ID
            result: run_task 返回的结果字典

        Returns:
            整理后的摘要字典（同时已写盘并缓存）
        """
        summary = self._build_task_summary(task_id, result)
        self._task_summaries[task_id] = summary

        save_path = os.path.join(self.run_dir, f"summary_task{task_id}.json")
        self._dump_json(summary, save_path, label=f"任务{task_id}摘要")
        return summary

    def save_run_summary(self, task_results: Dict[int, Any], total_time: float) -> None:
        """
        保存全局汇总（``summary_all.json``）与 Markdown 报告（``report.md``）。

        Args:
            task_results: ``{task_id: result}`` 全部任务结果
            total_time: 本次运行总耗时（秒）
        """
        self._save_global_summary(task_results, total_time)
        self._save_markdown_report(task_results, total_time)

    # ------------------------------------------------------------------
    # 结构化摘要构建
    # ------------------------------------------------------------------

    def _build_task_summary(self, task_id: int, result: Dict[str, Any]) -> Dict[str, Any]:
        """把 run_task 的原始结果整理成精简、稳定的摘要结构。"""
        literature = self._load_literature(task_id, result)

        iterations_summary = []
        for record in result.get("iterations", []):
            diag = record.get("diagnosis") or {}
            design = record.get("design") or {}
            exp = record.get("experiment") or {}
            hypotheses = diag.get("hypotheses") or []
            iterations_summary.append({
                "iteration": record.get("iteration"),
                "bottlenecks": diag.get("bottlenecks", []),
                "hypothesis": (hypotheses[0].get("description", "") if hypotheses else ""),
                "files_modified": design.get("files_modified", []),
                "validation_passed": design.get("validation_passed"),
                "smoke_test_passed": design.get("smoke_test_passed"),
                "metrics": exp.get("metrics", {}),
                "decision": exp.get("decision", ""),
                "reason": exp.get("reason", ""),
                "duration": exp.get("duration", 0),
            })

        return {
            "task_id": task_id,
            "task_label": TASK_LABELS.get(task_id, f"任务{task_id}"),
            "run_timestamp": self.run_timestamp,
            "status": result.get("status"),
            "duration": result.get("duration"),
            "num_iterations": len(result.get("iterations", [])),
            "best_metrics": result.get("best_metrics", {}),
            "submission_file": result.get("submission_file", ""),
            "literature": {
                "summary": literature.get("summary", ""),
                "data_insights": literature.get("data_insights", ""),
                "key_challenges": literature.get("key_challenges", []),
                "suggested_approaches": literature.get("suggested_approaches", []),
            },
            "iterations": iterations_summary,
        }

    def _load_literature(self, task_id: int, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        加载文献分析结果：优先用 result 内的 literature 字段，
        缺失时回落到磁盘上的 ``task{N}/task{N}/literature_summary.json``。
        """
        literature = result.get("literature") or {}
        if literature.get("summary"):
            return literature

        # 兼容两种目录布局：新版 task{N}/，旧版 task{N}/task{N}/（双重嵌套）
        candidates = [
            os.path.join(self.output_dir, f"task{task_id}", "literature_summary.json"),
            os.path.join(self.output_dir, f"task{task_id}", f"task{task_id}", "literature_summary.json"),
        ]
        for lit_path in candidates:
            if os.path.exists(lit_path):
                try:
                    with open(lit_path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    continue
        return literature

    # ------------------------------------------------------------------
    # 全局汇总
    # ------------------------------------------------------------------

    def _save_global_summary(self, task_results: Dict[int, Any], total_time: float) -> None:
        """写出所有任务的状态与最佳指标汇总。"""
        tasks_overview = {}
        for task_id, result in task_results.items():
            best_metrics = result.get("best_metrics", {})
            primary = pick_primary_metric(best_metrics)
            tasks_overview[f"task{task_id}"] = {
                "task_label": TASK_LABELS.get(task_id, f"任务{task_id}"),
                "status": result.get("status"),
                "num_iterations": len(result.get("iterations", [])),
                "best_metrics": best_metrics,
                "primary_metric": (
                    {"name": primary[0], "value": round(primary[1], 4)} if primary else None
                ),
                "duration": result.get("duration", 0),
                "submission_file": result.get("submission_file", ""),
            }

        global_summary = {
            "run_timestamp": self.run_timestamp,
            "generated_at": datetime.now().isoformat(),
            "total_time": total_time,
            "num_tasks": len(task_results),
            "tasks": tasks_overview,
        }
        save_path = os.path.join(self.run_dir, "summary_all.json")
        self._dump_json(global_summary, save_path, label="全局汇总")

    # ------------------------------------------------------------------
    # Markdown 报告
    # ------------------------------------------------------------------

    def _save_markdown_report(self, task_results: Dict[int, Any], total_time: float) -> None:
        """生成并写出人类可读的 Markdown 报告。"""
        lines: List[str] = []
        lines += self._render_header(task_results, total_time)
        lines += self._render_overview(task_results)
        for task_id in sorted(task_results.keys()):
            lines += self._render_task_section(task_id, task_results[task_id])

        content = "\n".join(lines).rstrip() + "\n"
        save_path = os.path.join(self.run_dir, "report.md")
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"[Summary] 运行报告已保存: {save_path}")
        except Exception as e:
            print(f"[Summary] 报告保存失败: {e}")

    def _render_header(self, task_results: Dict[int, Any], total_time: float) -> List[str]:
        """报告头部：运行元信息表。"""
        return [
            "# 自主科研运行报告",
            "",
            "| 字段 | 值 |",
            "|------|----|",
            f"| 运行标识 | `run_{self.run_timestamp}` |",
            f"| 生成时间 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |",
            f"| 总耗时 | {total_time:.1f}s |",
            f"| 任务数量 | {len(task_results)} |",
            "",
        ]

    def _render_overview(self, task_results: Dict[int, Any]) -> List[str]:
        """全局总览表：每个任务一行。"""
        lines = ["## 总览", "", "| 任务 | 类型 | 状态 | 迭代轮数 | 主要指标 | 耗时 |",
                 "|------|------|------|---------|---------|------|"]
        for task_id in sorted(task_results.keys()):
            result = task_results[task_id]
            label = TASK_LABELS.get(task_id, f"任务{task_id}")
            primary = pick_primary_metric(result.get("best_metrics", {}))
            metric_str = f"{primary[0]}={primary[1]:.4f}" if primary else "-"
            lines.append(
                f"| 任务 {task_id} | {label} | {md_cell(result.get('status', '-'))} "
                f"| {len(result.get('iterations', []))} | {md_cell(metric_str)} "
                f"| {result.get('duration', 0):.1f}s |"
            )
        lines.append("")
        return lines

    def _render_task_section(self, task_id: int, result: Dict[str, Any]) -> List[str]:
        """单个任务的完整报告区块。"""
        label = TASK_LABELS.get(task_id, f"任务{task_id}")
        literature = self._load_literature(task_id, result)
        lines: List[str] = [f"## 任务 {task_id} — {label}", ""]

        # —— 概况 ——
        lines += [
            "### 概况", "",
            "| 项目 | 值 |", "|------|----|",
            f"| 状态 | {md_cell(result.get('status', '-'))} |",
            f"| 迭代轮数 | {len(result.get('iterations', []))} |",
            f"| 耗时 | {result.get('duration', 0):.1f}s |",
            f"| 提交文件 | `{result.get('submission_file', '-')}` |",
            "",
        ]

        # —— 最佳指标 ——
        best_metrics = result.get("best_metrics") or {}
        metric_rows = []
        for key, value in best_metrics.items():
            formatted = format_value(value)
            if formatted is not None:
                metric_rows.append(f"| {key} | {formatted} |")
        if metric_rows:
            lines += ["### 最佳指标", "", "| 指标 | 值 |", "|------|----|"] + metric_rows + [""]

        # —— 关键挑战 ——
        challenges = self._dedup_clean(literature.get("key_challenges", []), limit=8)
        if challenges:
            lines += ["### 关键挑战", ""] + [f"- {c}" for c in challenges] + [""]

        # —— 优化方向 ——
        approaches = self._dedup_clean(literature.get("suggested_approaches", []), limit=8)
        if approaches:
            lines += ["### 优化方向", ""] + [f"- {a}" for a in approaches] + [""]

        # —— 迭代历史表 ——
        iterations = result.get("iterations") or []
        if iterations:
            lines += self._render_iteration_table(iterations)
            lines += self._render_iteration_details(iterations)

        # —— 文献综述全文（折叠，避免报告过长）——
        summary_text = literature.get("summary", "")
        if summary_text:
            lines += [
                "<details>",
                "<summary>📚 展开文献综述全文</summary>",
                "",
                summary_text,
                "",
                "</details>",
                "",
            ]

        # —— 数据概况（折叠）——
        data_insights = literature.get("data_insights", "")
        if data_insights:
            lines += [
                "<details>",
                "<summary>📊 展开数据概况</summary>",
                "",
                "```",
                data_insights,
                "```",
                "",
                "</details>",
                "",
            ]

        lines += ["---", ""]
        return lines

    def _render_iteration_table(self, iterations: List[Dict[str, Any]]) -> List[str]:
        """迭代历史紧凑表：轮次 / 假设方向 / 关键指标 / 决策。"""
        lines = ["### 迭代历史", "",
                 "| 轮次 | 假设方向 | 关键指标 | 决策 |",
                 "|------|---------|---------|------|"]
        for record in iterations:
            iter_num = record.get("iteration", "-")
            diag = record.get("diagnosis") or {}
            exp = record.get("experiment") or {}

            hypotheses = diag.get("hypotheses") or []
            hypothesis = hypotheses[0].get("description", "") if hypotheses else ""
            hypothesis_str = md_cell(truncate(hypothesis, 40)) if hypothesis else "-"

            primary = pick_primary_metric(exp.get("metrics") or {})
            metric_str = f"{primary[0]}={primary[1]:.4f}" if primary else "-"

            decision = md_cell(exp.get("decision", "-"))
            lines.append(f"| {iter_num} | {hypothesis_str} | {md_cell(metric_str)} | {decision} |")
        lines.append("")
        return lines

    def _render_iteration_details(self, iterations: List[Dict[str, Any]]) -> List[str]:
        """各轮决策详情（折叠）：瓶颈、假设、决策原因。"""
        lines = ["<details>", "<summary>🔍 展开各轮决策详情</summary>", ""]
        for record in iterations:
            iter_num = record.get("iteration", "-")
            diag = record.get("diagnosis") or {}
            exp = record.get("experiment") or {}

            decision = exp.get("decision", "-")
            lines.append(f"**第 {iter_num} 轮 · 决策 {decision}**")
            lines.append("")

            bottlenecks = diag.get("bottlenecks") or []
            if bottlenecks:
                lines.append(f"- 瓶颈：{'、'.join(str(b) for b in bottlenecks)}")

            hypotheses = diag.get("hypotheses") or []
            if hypotheses:
                lines.append(f"- 假设：{hypotheses[0].get('description', '')}")

            reason = exp.get("reason", "")
            if reason:
                lines.append(f"- 原因：{reason}")

            lines.append("")
        lines += ["</details>", ""]
        return lines

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    @staticmethod
    def _dedup_clean(items: List[Any], limit: int = 8) -> List[str]:
        """清洗文献条目并去重，最多保留 limit 条。"""
        seen = set()
        result = []
        for item in items:
            cleaned = clean_bullet(item)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _dump_json(data: Dict[str, Any], path: str, label: str = "文件") -> None:
        """统一的 JSON 落盘：UTF-8、保留中文、缩进 2。"""
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"[Summary] {label}已保存: {path}")
        except Exception as e:
            print(f"[Summary] {label}保存失败: {e}")
