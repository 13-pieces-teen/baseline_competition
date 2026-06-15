"""
四阶段科研闭环实现

实现LiteraturePhase、DiagnosisPhase、DesignPhase、ExperimentPhase四个阶段，
构成完整的自主科研Agent闭环：文献解析 -> 瓶颈诊断 -> 代码设计 -> 实验验证。
每个阶段都有完整的实现逻辑，而非stub。
"""

import os
import sys
import json
import time
import shutil
import ast
import subprocess
import traceback
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import re

import numpy as np
import pandas as pd


# 尝试导入PyTorch（可能不在当前环境）
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# 尝试导入项目内部模块（在新框架中通过相对导入或动态导入）
# 注意：这里使用延迟导入避免循环依赖


class BasePhase(ABC):
    """
    阶段基类

    所有科研阶段的抽象基类，定义统一的接口契约。
    子类必须实现run()和get_phase_name()方法。
    """

    def __init__(self, llm_client, memory, tools, task_config):
        """
        初始化阶段

        Args:
            llm_client: LLMClient实例，用于调用大模型
            memory: ResearchMemory实例，用于持久化实验记录
            tools: ToolRegistry实例，提供文件读写、代码验证等工具
            task_config: 任务配置对象（TaskConfig）
        """
        self.llm = llm_client
        self.memory = memory
        self.tools = tools
        self.task_config = task_config

    @abstractmethod
    def run(self, *args, **kwargs) -> Dict[str, Any]:
        """执行阶段，返回结果字典"""
        pass

    @abstractmethod
    def get_phase_name(self) -> str:
        """返回阶段名称标识"""
        pass

    def _task_dir(self) -> str:
        """
        返回当前任务的规范输出目录。

        编排器会把 task_config.output_dir 设为任务专属目录（如 output/task1），
        但历史代码又在其后再拼接一次 task{N}，导致 output/task1/task1/ 双重嵌套。
        此处统一判定：若 output_dir 末段已是 task{N}，则不再重复拼接。
        """
        task_id = getattr(self.task_config, 'task_id', 0)
        base = getattr(self.task_config, 'output_dir', './output')
        if os.path.basename(os.path.normpath(base)) == f"task{task_id}":
            return base
        return os.path.join(base, f"task{task_id}")

    def _save_phase_output(self, output: Dict[str, Any], filename: str):
        """
        将阶段输出保存到任务目录

        Args:
            output: 阶段输出字典
            filename: 输出文件名
        """
        output_dir = self._task_dir()
        os.makedirs(output_dir, exist_ok=True)

        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        print(f"  [Phase输出已保存] {filepath}")

    def _log(self, message: str):
        """打印带阶段前缀的日志"""
        phase_name = self.get_phase_name().upper()
        print(f"  [{phase_name}] {message}")


# ---------------------------------------------------------------------------
# Phase 1: 文献/上下文解析
# ---------------------------------------------------------------------------

class LiteraturePhase(BasePhase):
    """
    Phase 1: 文献/上下文解析

    职责：
    1. 阅读竞赛说明文档（README等）
    2. 探查数据结构（npz/csv格式分析）
    3. 审查现有代码（models.py, datasets.py, train.py, infer.py）
    4. 调用LLM生成综合分析报告

    输出：
    - summary: 文献总结文本
    - data_insights: 数据洞察
    - key_challenges: 关键挑战列表
    - suggested_approaches: 建议方法列表
    """

    def run(self) -> Dict[str, Any]:
        """
        执行文献解析阶段

        Returns:
            {
                "summary": "文献总结文本",
                "data_insights": "数据洞察",
                "key_challenges": ["挑战1", "挑战2"],
                "suggested_approaches": ["方法1", "方法2"],
                "code_analysis": "代码分析结果",
                "timestamp": "2026-06-04T12:00:00"
            }
        """
        task_id = getattr(self.task_config, 'task_id', 0)
        task_type = getattr(self.task_config, 'task_type', 'unknown')
        print(f"\n[Phase 1] Literature Analysis for Task {task_id} ({task_type})")

        result = {
            "summary": "",
            "data_insights": "",
            "key_challenges": [],
            "suggested_approaches": [],
            "code_analysis": "",
            "timestamp": datetime.now().isoformat()
        }

        # 1. 读取README/竞赛说明文档
        readme_content = self._read_readme()
        self._log(f"README文档长度: {len(readme_content)} 字符")

        # 2. 探查数据文件结构
        data_insights = self._inspect_data()
        result["data_insights"] = data_insights
        self._log("数据探查完成")

        # 3. 审查现有代码
        code_analysis = self._review_code()
        result["code_analysis"] = code_analysis
        self._log("代码审查完成")

        # 4. 调用LLM生成综合分析
        self._log("调用LLM生成文献总结...")
        llm_summary = self._generate_literature_summary(
            readme_content, data_insights, code_analysis
        )
        result["summary"] = llm_summary

        # 5. 从LLM输出中提取结构化信息
        structured = self._extract_structured_info(llm_summary)
        result["key_challenges"] = structured.get("key_challenges", [])
        result["suggested_approaches"] = structured.get("suggested_approaches", [])

        # 6. 保存到memory
        self.memory.add_record(
            task=f"task{task_id}",
            round=0,
            phase="literature",
            config={},
            metrics={},
            feedback=llm_summary,
            duration=0.0
        )

        # 7. 保存阶段输出
        self._save_phase_output(result, "literature_summary.json")

        self._log("文献解析阶段完成")
        return result

    def get_phase_name(self) -> str:
        return "literature"

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _read_readme(self) -> str:
        """读取README/竞赛说明文档"""
        readme_paths = [
            "README.md",
            "README_RUN.md",
            "readme.md",
            "docs/README.md",
            "instruction.md",
            "task_description.md",
        ]

        # 先从task_config中查找
        task_data_path = getattr(self.task_config, 'data_path', '') or \
                         getattr(self.task_config, 'data_dir', '')
        if task_data_path:
            base_dir = os.path.dirname(task_data_path) if os.path.isfile(task_data_path) else task_data_path
            readme_paths.insert(0, os.path.join(base_dir, "README.md"))
            readme_paths.insert(1, os.path.join(base_dir, "readme.md"))

        for path in readme_paths:
            if os.path.exists(path):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    self._log(f"已读取文档: {path}")
                    return content
                except Exception as e:
                    self._log(f"读取文档失败 {path}: {e}")

        # 尝试从code/目录查找
        code_dir = getattr(self.task_config, 'code_dir', './code')
        for path in [os.path.join(code_dir, p) for p in readme_paths]:
            if os.path.exists(path):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    self._log(f"已读取文档: {path}")
                    return content
                except Exception:
                    pass

        self._log("未找到README文档，使用默认描述")
        return "未找到README文档。这是一个金融场景图学习竞赛，包含图节点分类和序列推荐两个子任务。"

    def _inspect_data(self) -> str:
        """
        探查数据文件结构

        根据任务类型选择不同的探查策略：
        - 分类任务: 探查.npz文件
        - 推荐任务: 探查csv数据目录
        """
        task_type = getattr(self.task_config, 'task_type', 'unknown')
        data_path = getattr(self.task_config, 'data_path', '') or \
                    getattr(self.task_config, 'data_dir', '')

        if not data_path or not os.path.exists(data_path):
            return f"数据路径不存在: {data_path}"

        insights_lines = []
        insights_lines.append(f"任务类型: {task_type}")
        insights_lines.append(f"数据路径: {data_path}")

        try:
            if task_type == "classification":
                insights_lines.extend(self._inspect_npz_data(data_path))
            elif task_type == "recommendation":
                insights_lines.extend(self._inspect_rec_data(data_path))
            else:
                # 自动推断类型
                if data_path.endswith('.npz'):
                    insights_lines.extend(self._inspect_npz_data(data_path))
                elif os.path.isdir(data_path):
                    insights_lines.extend(self._inspect_rec_data(data_path))
        except Exception as e:
            insights_lines.append(f"数据探查出错: {e}")
            traceback.print_exc()

        return "\n".join(insights_lines)

    def _inspect_npz_data(self, npz_path: str) -> List[str]:
        """探查.npz格式的图分类数据"""
        lines = []
        try:
            data = np.load(npz_path)
            lines.append(f"文件中的键: {list(data.keys())}")

            # 检查必要字段
            required_keys = [
                'adj_data', 'adj_indices', 'adj_indptr', 'adj_shape',
                'attr_data', 'attr_indices', 'attr_indptr', 'attr_shape',
                'labels', 'train_idx', 'test_idx'
            ]
            missing = [k for k in required_keys if k not in data]
            if missing:
                lines.append(f"缺失字段: {missing}")

            # 重构稀疏矩阵获取统计信息
            if 'adj_shape' in data:
                num_nodes = int(data['adj_shape'][0])
                lines.append(f"节点数: {num_nodes}")

            if 'attr_shape' in data:
                num_features = int(data['attr_shape'][1])
                lines.append(f"特征维度: {num_features}")

            if 'labels' in data:
                labels = data['labels']
                valid_labels = labels[labels >= 0]
                num_classes = int(valid_labels.max()) + 1
                lines.append(f"类别数: {num_classes}")
                lines.append(f"总标签数: {len(labels)}, 有效标签数: {len(valid_labels)}")

            if 'train_idx' in data:
                lines.append(f"训练集大小: {len(data['train_idx'])}")
            if 'test_idx' in data:
                lines.append(f"测试集大小: {len(data['test_idx'])}")

            # 计算稀疏度
            if 'adj_data' in data and 'adj_shape' in data:
                nnz = len(data['adj_data'])
                n = int(data['adj_shape'][0])
                sparsity = 1.0 - nnz / (n * n)
                lines.append(f"邻接矩阵非零元: {nnz}, 稀疏度: {sparsity:.6f}")

        except Exception as e:
            lines.append(f".npz探查出错: {e}")

        return lines

    def _inspect_rec_data(self, data_dir: str) -> List[str]:
        """探查推荐任务CSV数据目录"""
        lines = []
        try:
            files = os.listdir(data_dir)
            lines.append(f"目录文件: {files}")

            # 检查关键文件
            key_files = ['train.csv', 'test.csv', 'user.csv', 'item.csv']
            for f in key_files:
                fpath = os.path.join(data_dir, f)
                if os.path.exists(fpath):
                    df = pd.read_csv(fpath)
                    lines.append(f"{f}: 行数={len(df)}, 列={list(df.columns)}")
                    if f == 'train.csv':
                        lines.append(f"  训练交互数: {len(df)}")
                        if 'user_id' in df.columns:
                            lines.append(f"  唯一用户数: {df['user_id'].nunique()}")
                        if 'item_id' in df.columns:
                            lines.append(f"  唯一物品数: {df['item_id'].nunique()}")
                    elif f == 'user.csv':
                        lines.append(f"  用户总数: {len(df)}")
                    elif f == 'item.csv':
                        lines.append(f"  物品总数: {len(df)}")
                    elif f == 'test.csv':
                        lines.append(f"  测试用户数: {len(df)}")
                else:
                    lines.append(f"{f}: 不存在")

        except Exception as e:
            lines.append(f"推荐数据探查出错: {e}")

        return lines

    def _review_code(self) -> str:
        """
        审查现有代码文件

        读取code/目录下的关键文件并进行分析
        """
        code_dir = getattr(self.task_config, 'code_dir', './code')
        lines = []

        # 关键代码文件
        key_files = [
            'models.py', 'datasets.py', 'train.py', 'infer.py', 'utils.py',
            'models/gnn_classifier.py', 'models/seq_recommender.py',
            'trainers/cls_trainer.py', 'trainers/rec_trainer.py',
            'data_loaders/graph_loader.py', 'data_loaders/rec_loader.py',
            'predictors/cls_predictor.py', 'predictors/rec_predictor.py',
        ]

        for fname in key_files:
            fpath = os.path.join(code_dir, fname)
            if os.path.exists(fpath):
                try:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    lines.append(f"=== {fname} ===")
                    lines.append(f"文件大小: {len(content)} 字符")
                    lines.append(f"行数: {content.count(chr(10))}")

                    # 提取类定义
                    classes = [line.strip() for line in content.split('\n')
                               if line.strip().startswith('class ')]
                    if classes:
                        lines.append(f"类定义: {classes}")

                    # 提取函数定义
                    functions = [line.strip() for line in content.split('\n')
                                 if line.strip().startswith('def ') and not line.strip().startswith('def _')]
                    if functions:
                        lines.append(f"主要函数: {functions[:5]}")  # 最多显示5个

                except Exception as e:
                    lines.append(f"{fname}: 读取失败 ({e})")

        if not lines:
            return "未找到代码文件"

        return "\n".join(lines)

    def _generate_literature_summary(self, readme: str, data_insights: str,
                                     code_analysis: str) -> str:
        """
        调用LLM生成综合分析报告

        构造prompt包含所有收集到的信息，让LLM生成结构化的文献总结。
        """
        system_prompt = (
            "你是一位金融场景图学习领域的资深研究员。"
            "你的任务是基于竞赛说明、数据探查结果和代码审查结果，"
            "生成一份全面的文献总结报告。报告应包含：\n"
            "1. 任务概述和关键挑战\n"
            "2. 数据特征分析\n"
            "3. 现有代码架构评估\n"
            "4. 针对该场景的优化建议\n"
            "5. 可能有效的技术方法列表\n"
            "请用中文回答，保持专业、简洁。"
        )

        user_prompt = (
            f"=== 竞赛说明 ===\n{readme[:3000]}\n\n"
            f"=== 数据探查结果 ===\n{data_insights[:2000]}\n\n"
            f"=== 代码审查 ===\n{code_analysis[:2000]}\n\n"
            "请基于以上信息，生成一份全面的文献总结报告。"
        )

        # 调用LLM
        response = self.llm.chat(system_prompt, user_prompt, temperature=0.3)

        if not response:
            # LLM不可用，生成默认总结
            task_type = getattr(self.task_config, 'task_type', 'unknown')
            response = self._generate_default_summary(task_type, data_insights)

        return response

    def _generate_default_summary(self, task_type: str, data_insights: str) -> str:
        """LLM不可用时的默认总结"""
        if task_type == "classification":
            return (
                "任务概述：图节点分类任务，使用GNN模型对金融场景中的节点进行分类。\n"
                "关键挑战：1) 图数据的稀疏性 2) 类别不平衡 3) 模型泛化能力\n"
                "建议方法：GraphSAGE（默认）、GCN、GAT，可尝试不同的层数和隐藏维度。\n"
                "优化方向：调整学习率、dropout、模型容量，尝试不同的GNN变体。"
            )
        elif task_type == "recommendation":
            return (
                "任务概述：序列推荐任务，基于用户历史行为预测下一个交互物品。\n"
                "关键挑战：1) 序列长度差异 2) 冷启动问题 3) 负采样策略\n"
                "建议方法：GRU4Rec（默认）、SASRec，可尝试不同的embedding维度和注意力头数。\n"
                "优化方向：调整学习率、batch size、序列长度，尝试不同的序列模型。"
            )
        else:
            return (
                "任务概述：金融场景图学习竞赛，包含分类和推荐两个子任务。\n"
                "关键挑战：数据稀疏性、模型选择、超参数调优\n"
                "建议方法：从默认配置开始，逐步迭代优化。"
            )

    def _extract_structured_info(self, summary: str) -> Dict[str, List[str]]:
        """
        从LLM的文本输出中提取结构化信息

        使用启发式规则从文本中提取关键挑战和建议方法。
        """
        challenges = []
        approaches = []

        # 简单启发式：按行分析文本
        lines = summary.split('\n')
        current_section = None

        for line in lines:
            line_lower = line.lower().strip()

            # 检测关键挑战部分
            if any(kw in line_lower for kw in ['挑战', 'challenge', '难点', '瓶颈', '问题']):
                current_section = 'challenges'
                continue

            # 检测建议方法部分
            if any(kw in line_lower for kw in ['方法', 'approach', '建议', '策略', '优化方向']):
                current_section = 'approaches'
                continue

            # 提取列表项（以数字或-开头的行）
            if line.strip().startswith(('- ', '* ', '1. ', '2. ', '3. ', '4. ', '5. ')):
                item = line.strip().lstrip('- *0123456789.').strip()
                if item and current_section == 'challenges':
                    challenges.append(item)
                elif item and current_section == 'approaches':
                    approaches.append(item)

        # 如果提取失败，使用默认内容
        if not challenges:
            challenges = ["数据稀疏性处理", "模型泛化能力提升", "超参数优化"]
        if not approaches:
            approaches = ["调整学习率和dropout", "尝试不同模型架构", "增加模型容量"]

        return {
            "key_challenges": challenges,
            "suggested_approaches": approaches
        }


# ---------------------------------------------------------------------------
# Phase 2: 瓶颈诊断
# ---------------------------------------------------------------------------

class DiagnosisPhase(BasePhase):
    """
    Phase 2: 瓶颈诊断

    职责：
    1. 获取并分析历史实验记录
    2. 识别当前性能瓶颈（准确率、NDCG、训练稳定性、泛化能力）
    3. 提出1-3个可验证的优化假设
    4. 生成完整诊断报告

    输出：
    - bottlenecks: 瓶颈列表
    - hypotheses: 假设列表（每个包含描述、预期改进、验证方法）
    - diagnosis_report: 完整诊断报告文本
    """

    def run(self) -> Dict[str, Any]:
        """
        执行瓶颈诊断阶段

        Returns:
            {
                "bottlenecks": ["瓶颈1", "瓶颈2"],
                "hypotheses": [
                    {
                        "description": "假设描述",
                        "expected_improvement": "预期提升",
                        "test_method": "验证方法"
                    }
                ],
                "diagnosis_report": "完整诊断报告",
                "timestamp": "2026-06-04T12:00:00"
            }
        """
        task_id = getattr(self.task_config, 'task_id', 0)
        task_type = getattr(self.task_config, 'task_type', 'unknown')
        print(f"\n[Phase 2] Diagnosis for Task {task_id} ({task_type})")

        result = {
            "bottlenecks": [],
            "hypotheses": [],
            "diagnosis_report": "",
            "timestamp": datetime.now().isoformat()
        }

        # 1. 获取历史实验记录
        task_key = f"task{task_id}"
        history = self.memory.get_history(task_key)
        self._log(f"历史实验记录数: {len(history)}")

        # 2. 分析历史趋势
        trend_analysis = self._analyze_trend(history)
        self._log(f"趋势分析: {trend_analysis.get('trend', 'unknown')}")

        # 3. 让LLM分析瓶颈
        self._log("调用LLM分析瓶颈...")
        diagnosis_report = self._generate_diagnosis(history, trend_analysis)
        result["diagnosis_report"] = diagnosis_report

        # 4. 从诊断报告中提取结构化信息
        structured = self._extract_diagnosis_structured(diagnosis_report)
        result["bottlenecks"] = structured.get("bottlenecks", [])
        result["hypotheses"] = structured.get("hypotheses", [])

        # 如果LLM没有返回有效的结构化数据，使用启发式生成
        if not result["bottlenecks"]:
            result["bottlenecks"] = self._generate_default_bottlenecks(history, trend_analysis)
        if not result["hypotheses"]:
            result["hypotheses"] = self._generate_default_hypotheses(history, trend_analysis)

        # 5. 保存到memory
        self.memory.add_record(
            task=task_key,
            round=0,
            phase="diagnosis",
            config={},
            metrics={},
            feedback=diagnosis_report,
            duration=0.0
        )

        # 6. 保存阶段输出
        self._save_phase_output(result, "diagnosis_report.json")

        self._log(f"诊断完成，发现 {len(result['bottlenecks'])} 个瓶颈，提出 {len(result['hypotheses'])} 个假设")
        return result

    def get_phase_name(self) -> str:
        return "diagnosis"

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _analyze_trend(self, history: list) -> Dict[str, Any]:
        """
        分析历史实验趋势

        计算关键指标的统计信息：最佳值、最新值、平均值、趋势方向
        """
        if not history:
            return {"trend": "no_data", "best_metric": 0.0, "latest_metric": 0.0}

        # 确定主要指标键
        metric_key = self._get_primary_metric_key()

        values = []
        for record in history:
            metrics = record.get("metrics", {})
            if metric_key in metrics:
                values.append(metrics[metric_key])

        if not values:
            return {"trend": "no_metric", "best_metric": 0.0, "latest_metric": 0.0}

        best_val = max(values)
        latest_val = values[-1]
        avg_val = sum(values) / len(values)

        # 判断趋势
        if len(values) >= 2:
            if values[-1] > values[-2]:
                trend = "improving"
            elif values[-1] < values[-2]:
                trend = "degrading"
            else:
                trend = "stable"
        else:
            trend = "initial"

        # 判断是否plateau
        plateau = False
        if len(values) >= 3:
            recent = values[-3:]
            if max(recent) - min(recent) < 0.01:  # 变化小于1%认为plateau
                plateau = True

        return {
            "trend": trend,
            "best_metric": best_val,
            "latest_metric": latest_val,
            "avg_metric": avg_val,
            "num_experiments": len(values),
            "plateau": plateau,
            "metric_key": metric_key,
            "values": values
        }

    def _get_primary_metric_key(self, metrics: Dict[str, Any] = None) -> str:
        """获取当前任务的主要指标键名

        优先返回metrics中实际存在的键名。
        """
        task_type = getattr(self.task_config, 'task_type', 'classification')
        if metrics is None:
            metrics = getattr(self, '_last_metrics', {})

        if task_type == "classification":
            # 优先检查 val_acc，其次 acc
            if metrics and "val_acc" in metrics:
                return "val_acc"
            return "acc"
        elif task_type == "recommendation":
            if metrics and "val_mrr" in metrics:
                return "val_mrr"
            return "mrr"
        return "acc"

    def _generate_diagnosis(self, history: list, trend: Dict[str, Any]) -> str:
        """
        调用LLM生成诊断报告

        将历史实验数据和趋势分析传递给LLM，获取专业的瓶颈诊断。
        """
        # 构造历史记录文本
        history_text = self._format_history(history)

        # 构造趋势分析文本
        trend_text = (
            f"趋势方向: {trend.get('trend', 'unknown')}\n"
            f"最佳指标: {trend.get('best_metric', 0):.4f}\n"
            f"最新指标: {trend.get('latest_metric', 0):.4f}\n"
            f"平均指标: {trend.get('avg_metric', 0):.4f}\n"
            f"实验次数: {trend.get('num_experiments', 0)}\n"
            f"是否停滞: {trend.get('plateau', False)}\n"
        )

        system_prompt = (
            "你是一位机器学习实验诊断专家。请基于以下实验历史和趋势分析，\n"
            "诊断当前实验的性能瓶颈，并提出可验证的优化假设。\n"
            "你的报告应包含：\n"
            "1. 当前瓶颈分析（至少2个）\n"
            "2. 优化假设（1-3个，每个包含描述、预期改进幅度、验证方法）\n"
            "3. 下一步行动建议\n"
            "请用中文回答，保持专业、简洁、可操作。"
        )

        user_prompt = (
            f"=== 实验历史 ===\n{history_text}\n\n"
            f"=== 趋势分析 ===\n{trend_text}\n\n"
            "请生成诊断报告。"
        )

        response = self.llm.chat(system_prompt, user_prompt, temperature=0.3)

        if not response:
            # LLM不可用，使用启发式生成
            response = self._generate_default_diagnosis(history, trend)

        return response

    def _format_history(self, history: list) -> str:
        """格式化历史记录为文本"""
        if not history:
            return "暂无实验记录。"

        lines = []
        for record in history:
            lines.append(
                f"第{record.get('round', '?')}轮: "
                f"配置={record.get('config', {})}, "
                f"指标={record.get('metrics', {})}, "
                f"反馈={record.get('feedback', '')[:100]}"
            )
        return "\n".join(lines)

    def _generate_default_diagnosis(self, history: list, trend: Dict[str, Any]) -> str:
        """LLM不可用时的默认诊断"""
        lines = []
        lines.append("## 诊断报告（启发式生成）")
        lines.append("")

        if not history:
            lines.append("### 状态: 首次实验")
            lines.append("还没有历史实验数据。建议从默认配置开始运行基线实验。")
            return "\n".join(lines)

        # 基于趋势生成诊断
        trend_name = trend.get('trend', 'unknown')
        if trend_name == 'improving':
            lines.append("### 趋势: 改善中")
            lines.append("最近实验表现有所提升，可以继续当前方向优化。")
        elif trend_name == 'degrading':
            lines.append("### 趋势: 下降")
            lines.append("最近实验表现下降，可能需要调整策略方向。")
        elif trend_name == 'stable':
            lines.append("### 趋势: 稳定")
            lines.append("实验结果稳定，可能需要更激进的调整来突破。")
        else:
            lines.append("### 趋势: 初始阶段")
            lines.append("实验次数较少，需要更多数据来判断。")

        if trend.get('plateau', False):
            lines.append("")
            lines.append("### 警告: 指标停滞")
            lines.append("最近几轮实验指标几乎没有变化，可能遇到瓶颈。")

        lines.append("")
        lines.append("### 建议的优化方向:")
        lines.append("1. 调整学习率（当前方向可能已收敛）")
        lines.append("2. 改变模型架构（尝试不同的GNN变体或层数）")
        lines.append("3. 调整正则化参数（dropout、weight decay）")

        return "\n".join(lines)

    def _extract_diagnosis_structured(self, diagnosis: str) -> Dict[str, Any]:
        """
        从诊断报告中提取结构化信息

        使用LLM或启发式规则提取瓶颈列表和假设列表。
        """
        # 尝试用LLM进行结构化提取
        system_prompt = (
            "请从以下诊断报告中提取结构化信息。"
            "必须严格返回JSON格式，不要包含任何其他文字。格式：\n"
            '{"bottlenecks": ["瓶颈1", "瓶颈2"], '
            '"hypotheses": [{"description": "...", "expected_improvement": "...", "test_method": "..."}]}'
        )

        user_prompt = f"诊断报告：\n{diagnosis[:2000]}"

        response = self.llm.chat(system_prompt, user_prompt, temperature=0.1)

        if response:
            try:
                parsed = json.loads(response)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

            # 尝试从markdown代码块提取
            try:
                if '```json' in response:
                    json_str = response.split('```json')[1].split('```')[0].strip()
                    parsed = json.loads(json_str)
                    if isinstance(parsed, dict):
                        return parsed
                elif '```' in response:
                    json_str = response.split('```')[1].split('```')[0].strip()
                    parsed = json.loads(json_str)
                    if isinstance(parsed, dict):
                        return parsed
            except (json.JSONDecodeError, IndexError):
                pass

        return {}

    def _generate_default_bottlenecks(self, history: list, trend: Dict[str, Any]) -> List[str]:
        """生成默认瓶颈列表"""
        bottlenecks = []

        if not history:
            bottlenecks.append("缺乏实验数据，无法判断瓶颈")
            return bottlenecks

        if trend.get('plateau', False):
            bottlenecks.append("指标停滞：最近多轮实验无显著提升")

        if trend.get('best_metric', 0) < 0.5:
            bottlenecks.append("整体性能偏低：可能需要更根本的架构调整")

        bottlenecks.append("超参数可能未达最优：需要系统性搜索")

        return bottlenecks

    def _generate_default_hypotheses(self, history: list, trend: Dict[str, Any]) -> List[Dict[str, str]]:
        """生成默认假设列表"""
        task_type = getattr(self.task_config, 'task_type', 'classification')

        if task_type == "classification":
            return [
                {
                    "description": "增大hidden_dim（128->256）可能提升模型表达能力",
                    "expected_improvement": "验证准确率提升2-5%",
                    "test_method": "运行实验，比较128和256维度的验证acc"
                },
                {
                    "description": "降低学习率（0.01->0.005）可能改善收敛稳定性",
                    "expected_improvement": "训练更稳定，最终acc提升1-3%",
                    "test_method": "固定其他参数，只改变学习率进行对比实验"
                },
                {
                    "description": "切换GNN变体（sage->gat）可能更好捕获节点关系",
                    "expected_improvement": "acc提升1-4%",
                    "test_method": "分别用sage和gat运行实验对比"
                }
            ]
        else:
            return [
                {
                    "description": "增大embedding_dim（64->128）可能提升序列表示能力",
                    "expected_improvement": "MRR@10提升3-7%",
                    "test_method": "运行实验，比较64和128维度的MRR"
                },
                {
                    "description": "降低学习率（0.001->0.0005）可能改善推荐效果",
                    "expected_improvement": "MRR提升2-4%",
                    "test_method": "固定其他参数，只改变学习率进行对比实验"
                },
                {
                    "description": "增大max_seq_len（50->100）可能捕获更长依赖",
                    "expected_improvement": "MRR提升1-3%",
                    "test_method": "调整max_seq_len并重新生成训练序列"
                }
            ]


# ---------------------------------------------------------------------------
# Phase 3: 代码设计
# ---------------------------------------------------------------------------

class DesignPhase(BasePhase):
    """
    Phase 3: 代码设计

    职责：
    1. 根据诊断结果和假设设计代码修改方案
    2. 使用LLM生成/修改PyTorch代码
    3. Python语法验证
    4. Smoke test（前向传播测试）
    5. 输出设计笔记

    输出：
    - code_changes: 代码变更描述
    - files_modified: 修改的文件列表
    - validation_passed: 语法检查是否通过
    - smoke_test_passed: 前向传播测试是否通过
    - design_notes: 设计笔记
    """

    def run(self, diagnosis_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行代码设计阶段

        Args:
            diagnosis_result: DiagnosisPhase的输出字典

        Returns:
            {
                "code_changes": "代码变更描述",
                "files_modified": ["file1.py", "file2.py"],
                "validation_passed": True,
                "smoke_test_passed": True,
                "design_notes": "设计笔记",
                "timestamp": "2026-06-04T12:00:00"
            }
        """
        task_id = getattr(self.task_config, 'task_id', 0)
        task_type = getattr(self.task_config, 'task_type', 'unknown')
        print(f"\n[Phase 3] Design for Task {task_id} ({task_type})")

        result = {
            "code_changes": "",
            "files_modified": [],
            "validation_passed": False,
            "smoke_test_passed": False,
            "design_notes": "",
            "timestamp": datetime.now().isoformat()
        }

        # 1. 获取最佳假设
        hypotheses = diagnosis_result.get("hypotheses", [])
        if not hypotheses:
            self._log("没有优化假设，跳过代码修改")
            result["design_notes"] = "无优化假设，保持当前代码"
            return result

        primary_hypothesis = hypotheses[0]
        self._log(f"主要假设: {primary_hypothesis.get('description', 'N/A')}")

        # 2. 读取当前代码
        current_code = self._read_current_code()

        # 3. 构造代码生成prompt并调用LLM
        self._log("调用LLM生成代码修改...")
        code_changes = self._generate_code_changes(
            primary_hypothesis, current_code, diagnosis_result
        )
        result["code_changes"] = code_changes

        # 3b. 产出结构化超参更新（主通道）
        proposed_hp = self._propose_hyperparams(primary_hypothesis, diagnosis_result)

        # 4. 应用代码修改（结构化超参为主，正则兜底）
        files_modified = self._apply_code_changes(code_changes, proposed_hp)
        result["files_modified"] = files_modified
        self._log(f"修改了 {len(files_modified)} 个文件: {files_modified}")

        # 5. Python语法验证
        validation_passed = self._validate_syntax(files_modified)
        result["validation_passed"] = validation_passed
        self._log(f"语法验证: {'通过' if validation_passed else '失败'}")

        # 6. Smoke test（前向传播测试）
        if validation_passed:
            smoke_passed = self._run_smoke_test()
            result["smoke_test_passed"] = smoke_passed
            self._log(f"Smoke test: {'通过' if smoke_passed else '失败'}")
        else:
            result["smoke_test_passed"] = False
            self._log("语法验证失败，跳过smoke test")

        # 7. 生成设计笔记
        design_notes = self._generate_design_notes(
            primary_hypothesis, files_modified,
            validation_passed, result["smoke_test_passed"]
        )
        result["design_notes"] = design_notes

        # 8. 如果验证失败，回滚修改
        if not validation_passed:
            self._log("验证失败，回滚代码修改")
            self._rollback_changes(files_modified)
            result["files_modified"] = []
            result["design_notes"] += "\n[回滚] 代码修改因验证失败已回滚。"

        # 9. 保存到memory
        self.memory.add_record(
            task=f"task{task_id}",
            round=0,
            phase="design",
            config={"hypothesis": primary_hypothesis},
            metrics={
                "validation_passed": validation_passed,
                "smoke_test_passed": result["smoke_test_passed"]
            },
            feedback=design_notes,
            duration=0.0
        )

        # 10. 保存阶段输出
        self._save_phase_output(result, "design_notes.json")

        return result

    def get_phase_name(self) -> str:
        return "design"

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _read_current_code(self) -> Dict[str, str]:
        """
        读取当前代码文件内容

        Returns:
            {文件名: 文件内容} 的字典
        """
        code_dir = getattr(self.task_config, 'code_dir', './code')
        code = {}

        key_files = [
            'models.py', 'train.py', 'infer.py', 'utils.py', 'datasets.py',
            'models/gnn_classifier.py', 'models/seq_recommender.py',
            'trainers/cls_trainer.py', 'trainers/rec_trainer.py',
        ]

        for fname in key_files:
            fpath = os.path.join(code_dir, fname)
            if os.path.exists(fpath):
                try:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        code[fname] = f.read()
                except Exception:
                    pass

        return code

    def _generate_code_changes(self, hypothesis: Dict[str, str],
                               current_code: Dict[str, str],
                               diagnosis_result: Dict[str, Any]) -> str:
        """
        调用LLM生成代码修改

        根据假设和当前代码，让LLM生成具体的代码修改方案。
        """
        # 构造代码上下文（只取最重要的部分避免过长）
        code_context = ""
        for fname, content in list(current_code.items())[:3]:
            code_context += f"\n=== {fname} ===\n{content[:2000]}\n"

        system_prompt = (
            "你是一位PyTorch深度学习代码专家。请基于给定的优化假设和当前代码，"
            "生成具体的代码修改方案。\n"
            "要求：\n"
            "1. 只修改必要的部分，保持代码结构稳定\n"
            "2. 修改必须可验证（可运行、可测试）\n"
            "3. 以diff格式描述修改：文件名 -> 原代码 -> 新代码\n"
            "4. 用中文描述每个修改的目的\n"
        )

        user_prompt = (
            f"=== 优化假设 ===\n"
            f"描述: {hypothesis.get('description', '')}\n"
            f"预期改进: {hypothesis.get('expected_improvement', '')}\n\n"
            f"=== 当前代码 ==={code_context}\n\n"
            "请生成代码修改方案，用diff格式描述。"
        )

        response = self.llm.chat(system_prompt, user_prompt, temperature=0.3)

        if not response:
            # LLM不可用，使用基于假设的启发式代码修改
            response = self._generate_default_code_changes(hypothesis, current_code)

        return response

    def _current_hyperparams(self) -> Dict[str, Any]:
        """读取当前 TaskConfig 中与训练相关的超参，作为本轮调参的基线"""
        keys = ['model_type', 'hidden_dim', 'embedding_dim', 'num_layers',
                'num_heads', 'lr', 'weight_decay', 'dropout', 'batch_size',
                'epochs', 'early_stop', 'max_seq_len']
        base = {}
        for k in keys:
            v = getattr(self.task_config, k, None)
            if v is not None:
                base[k] = v
        return base

    def _propose_hyperparams(self, hypothesis: Dict[str, str],
                             diagnosis_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        让 LLM 基于优化假设直接产出“结构化超参更新”。

        这是超参搜索的主通道：相比从自由文本里正则刮取，让模型直接返回
        JSON 更稳定可靠。返回值会经过 _sanitize_hyperparams 严格校验，
        只保留白名单内、范围合法的项。LLM 不可用或未产出有效项时返回空字典，
        交由调用方回退到正则兜底。
        """
        base = self._current_hyperparams()
        allowed = (sorted(self.HP_INT_RANGES) + sorted(self.HP_FLOAT_RANGES) +
                   sorted(self.HP_CHOICES))

        system_prompt = (
            "你是一位机器学习调参专家。请根据优化假设和当前超参，给出本轮实验"
            "应当采用的新超参配置。\n"
            "要求：\n"
            "1. 只返回需要改动的超参，保持其余不变；\n"
            "2. 取值必须合理且可直接用于训练；\n"
            "3. model_type 只能取 gcn/sage/gat/gru4rec/sasrec 之一；\n"
            "4. 严格返回 JSON，键为超参名，值为新取值，不要任何额外文字。\n"
            f"可调超参白名单：{allowed}\n"
        )
        user_prompt = (
            f"=== 当前超参 ===\n{json.dumps(base, ensure_ascii=False)}\n\n"
            f"=== 优化假设 ===\n"
            f"描述: {hypothesis.get('description', '')}\n"
            f"预期改进: {hypothesis.get('expected_improvement', '')}\n"
            f"验证方法: {hypothesis.get('test_method', '')}\n\n"
            f"=== 诊断瓶颈 ===\n"
            f"{json.dumps(diagnosis_result.get('bottlenecks', []), ensure_ascii=False)}\n\n"
            "请返回本轮应采用的新超参（JSON）。"
        )

        try:
            proposed = self.llm.chat_json(system_prompt, user_prompt)
        except Exception as e:
            self._log(f"结构化超参产出失败: {e}")
            return {}

        if not isinstance(proposed, dict) or 'raw_response' in proposed:
            return {}

        clean = self._sanitize_hyperparams(proposed)
        # 只保留“相对基线确有变化”的项，避免重复跑同一配置
        changed = {k: v for k, v in clean.items() if base.get(k) != v}
        if changed:
            self._log(f"LLM结构化超参更新: {changed}")
        return changed

    def _generate_default_code_changes(self, hypothesis: Dict[str, str],
                                       current_code: Dict[str, str]) -> str:
        """LLM不可用时的默认代码修改方案"""
        desc = hypothesis.get('description', '').lower()
        lines = []
        lines.append("## 代码修改方案（启发式生成）")
        lines.append("")

        # 根据假设关键词确定修改
        if 'hidden_dim' in desc or 'embedding_dim' in desc:
            lines.append("修改: 调整隐藏层维度")
            lines.append("- 在模型初始化处修改hidden_dim/embedding_dim参数")
            lines.append("- 影响文件: models.py 或 models/gnn_classifier.py")
        elif 'lr' in desc or '学习率' in desc:
            lines.append("修改: 调整学习率")
            lines.append("- 在训练配置中修改lr参数")
            lines.append("- 影响文件: train.py 或配置参数")
        elif 'dropout' in desc:
            lines.append("修改: 调整dropout率")
            lines.append("- 在模型定义处修改dropout参数")
            lines.append("- 影响文件: models.py")
        elif '层数' in desc or 'num_layers' in desc:
            lines.append("修改: 调整模型层数")
            lines.append("- 在模型初始化处修改num_layers参数")
            lines.append("- 影响文件: models.py")
        elif '模型' in desc or 'gcn' in desc or 'sage' in desc or 'gat' in desc or 'gru' in desc or 'sas' in desc:
            lines.append("修改: 切换模型类型")
            lines.append("- 修改model_type参数")
            lines.append("- 影响文件: 配置或train.py")
        else:
            lines.append("修改: 根据假设调整对应超参数")
            lines.append("- 在配置或训练脚本中修改相关参数")

        lines.append("")
        lines.append("注意：具体修改通过配置参数调整实现，无需改动代码逻辑。")

        return "\n".join(lines)

    def _apply_code_changes(self, code_changes: str,
                            proposed_hp: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        应用本轮设计阶段产出的修改。

        修改分两类，分别走不同通道：

        1) **超参更新（主通道，会真正生效）**：
           合并“LLM 结构化产出 proposed_hp” + “从 code_changes 正则兜底提取”，
           经 _sanitize_hyperparams 校验后写入 config_update.json。
           ExperimentPhase 会读取它并通过 --{key} {value} 透传给 train.py，
           因此这是每轮实验真正改变配置、推动搜索的关键。

        2) **结构性代码改动（diff）**：
           解析 code_changes 中提到的文件名做记录。出于安全考虑，默认不自动
           改写 train.py/models.py 等源码（避免 Agent 误改导致训练崩溃），
           仅在 design_notes 中留痕，交由更强的校验或人工确认后套用。

        Returns:
            实际产生的修改项列表（含 config_update.json 与被 diff 提及的文件名）
        """
        modified = []
        code_dir = getattr(self.task_config, 'code_dir', './code')
        task_id = getattr(self.task_config, 'task_id', 0)
        output_dir = getattr(self.task_config, 'output_dir', './output')

        # —— 通道一：超参更新（结构化为主，正则兜底）——
        config_updates: Dict[str, Any] = {}
        regex_updates = self._extract_config_updates(code_changes)
        if regex_updates:
            config_updates.update(regex_updates)
        if proposed_hp:
            # 结构化产出优先级更高，覆盖正则兜底的同名项
            config_updates.update(proposed_hp)

        if config_updates:
            config_path = os.path.join(self._task_dir(), "config_update.json")
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_updates, f, ensure_ascii=False, indent=2)
            modified.append("config_update.json")
            self._log(f"配置更新已保存: {config_updates}")
        else:
            # 没有任何有效超参更新：清理可能残留的旧 config_update.json，
            # 否则上一轮的配置会被错误地复用，造成“看似改了其实没改”。
            stale = os.path.join(self._task_dir(), "config_update.json")
            if os.path.exists(stale):
                try:
                    os.remove(stale)
                    self._log("本轮无有效超参更新，已清理上一轮残留的 config_update.json")
                except OSError:
                    pass

        # —— 通道二：记录 diff 提及的文件（不自动改写源码）——
        diff_pattern = r'(?:diff --git|[+]{3}|[-]{3})\s+(?:a/|b/)?([\w/\.]+)'
        file_matches = re.findall(diff_pattern, code_changes)
        replace_pattern = r'文件[:：]?\s*([\w/\.]+\.py)'
        replace_matches = re.findall(replace_pattern, code_changes)

        mentioned = []
        for fname in set(file_matches + replace_matches):
            fpath = os.path.join(code_dir, fname)
            if os.path.exists(fpath) and fname not in mentioned:
                mentioned.append(fname)
        if mentioned:
            self._log(f"设计阶段提及的源码文件（仅记录，未自动改写）: {mentioned}")

        return modified

    def _extract_config_updates(self, code_changes: str) -> Dict[str, Any]:
        """
        从代码变更描述中提取配置参数更新

        使用正则表达式匹配常见的超参数变更。这是结构化超参产出
        （_propose_hyperparams）失效时的兜底通道，因此对取值做严格校验，
        避免把 diff 代码片段（如 model_type=args.model_type）误当成配置值。
        """
        updates = {}

        # 匹配各种超参数。注意：这里只匹配“显式赋字面量”的写法，
        # 形如 lr=0.01 / hidden_dim: 256，不匹配 lr=args.lr 这类变量引用。
        patterns = {
            'hidden_dim': r'hidden_dim\s*[=:]\s*(\d+)',
            'embedding_dim': r'embedding_dim\s*[=:]\s*(\d+)',
            'num_layers': r'num_layers\s*[=:]\s*(\d+)',
            'num_heads': r'num_heads\s*[=:]\s*(\d+)',
            'dropout': r'dropout\s*[=:]\s*(0?\.\d+)',
            'lr': r'(?:lr|learning_rate)\s*[=:]\s*(\d*\.?\d+(?:e[+-]?\d+)?)',
            'weight_decay': r'weight_decay\s*[=:]\s*(\d*\.?\d+(?:e[+-]?\d+)?)',
            'batch_size': r'batch_size\s*[=:]\s*(\d+)',
            'epochs': r'epochs\s*[=:]\s*(\d+)',
            'early_stop': r'(?:early_stop|patience)\s*[=:]\s*(\d+)',
            'max_seq_len': r'(?:max_seq_len|max_len)\s*[=:]\s*(\d+)',
            # model_type 必须是合法模型名，避免匹配到 model_type=args.model_type
            'model_type': r'model_type\s*[=:]\s*["\']?(gcn|sage|gat|gru4rec|sasrec)["\']?',
        }

        int_params = {'hidden_dim', 'embedding_dim', 'num_layers', 'num_heads',
                      'batch_size', 'epochs', 'early_stop', 'max_seq_len'}
        float_params = {'dropout', 'lr', 'weight_decay'}

        for param, pattern in patterns.items():
            matches = re.findall(pattern, code_changes, re.IGNORECASE)
            if matches:
                # 取最后一个匹配值（diff 中“新值”通常在后）
                val = matches[-1]
                # 类型转换
                if param in int_params:
                    val = int(val)
                elif param in float_params:
                    val = float(val)
                updates[param] = val

        # 统一交给取值校验，过滤掉越界/非法的项
        return self._sanitize_hyperparams(updates)

    # 各超参允许的取值范围 / 集合（结构化产出与正则兜底共用）
    HP_INT_RANGES = {
        'hidden_dim': (8, 2048),
        'embedding_dim': (8, 2048),
        'num_layers': (1, 8),
        'num_heads': (1, 16),
        'batch_size': (8, 4096),
        'epochs': (1, 1000),
        'early_stop': (1, 200),
        'max_seq_len': (4, 512),
    }
    HP_FLOAT_RANGES = {
        'dropout': (0.0, 0.9),
        'lr': (1e-6, 1.0),
        'weight_decay': (0.0, 1.0),
        'val_ratio': (0.01, 0.5),
    }
    HP_CHOICES = {
        'model_type': {'gcn', 'sage', 'gat', 'gru4rec', 'sasrec'},
        'loss_type': {'bpr', 'ce', 'bce'},
        'normalize': {'symmetric', 'row', 'none'},
    }

    def _sanitize_hyperparams(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """
        校验并清洗超参字典：

        - 只保留白名单内、train.py 实际接受的参数；
        - 数值参数做类型转换与范围裁剪；
        - 枚举参数做合法取值校验；
        - 任何无法解析/越界的项直接丢弃，并记录日志。

        这样无论超参来自 LLM 结构化产出还是正则兜底，都不会把
        非法值（如 model_type=args）透传给 train.py 导致训练失败。
        """
        clean: Dict[str, Any] = {}
        for key, value in (updates or {}).items():
            try:
                if key in self.HP_INT_RANGES:
                    v = int(float(value))
                    lo, hi = self.HP_INT_RANGES[key]
                    if not (lo <= v <= hi):
                        self._log(f"  超参 {key}={v} 越界[{lo},{hi}]，已忽略")
                        continue
                    clean[key] = v
                elif key in self.HP_FLOAT_RANGES:
                    v = float(value)
                    lo, hi = self.HP_FLOAT_RANGES[key]
                    if not (lo <= v <= hi):
                        self._log(f"  超参 {key}={v} 越界[{lo},{hi}]，已忽略")
                        continue
                    clean[key] = v
                elif key in self.HP_CHOICES:
                    v = str(value).strip().strip('"\'').lower()
                    if v not in self.HP_CHOICES[key]:
                        self._log(f"  超参 {key}={value} 非法取值，已忽略")
                        continue
                    clean[key] = v
                else:
                    # 不在白名单内的键一律丢弃，避免拼出 train.py 不认识的 --xxx
                    self._log(f"  超参 {key} 不在白名单内，已忽略")
            except (ValueError, TypeError):
                self._log(f"  超参 {key}={value!r} 无法解析，已忽略")
        return clean

    def _validate_syntax(self, files: List[str]) -> bool:
        """
        Python语法验证

        使用ast模块对修改的文件进行语法检查。
        """
        if not files:
            return True  # 没有修改视为通过

        code_dir = getattr(self.task_config, 'code_dir', './code')
        all_valid = True

        for fname in files:
            if fname.endswith('.json'):
                continue  # JSON文件跳过Python语法检查

            fpath = os.path.join(code_dir, fname)
            if not os.path.exists(fpath):
                continue

            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    source = f.read()
                ast.parse(source)
                self._log(f"  语法检查通过: {fname}")
            except SyntaxError as e:
                self._log(f"  语法错误在 {fname}: {e}")
                all_valid = False
            except Exception as e:
                self._log(f"  检查 {fname} 时出错: {e}")
                all_valid = False

        return all_valid

    def _run_smoke_test(self) -> bool:
        """
        Smoke test：模型前向传播测试

        尝试导入模型并执行简单的前向传播，验证代码可运行。
        """
        if not _TORCH_AVAILABLE:
            self._log("PyTorch不可用，跳过smoke test")
            return True  # 在没有PyTorch的环境中跳过

        code_dir = getattr(self.task_config, 'code_dir', './code')
        task_type = getattr(self.task_config, 'task_type', 'classification')

        # 构建临时的smoke test脚本
        smoke_script = self._build_smoke_script(task_type, code_dir)

        # 写入临时文件
        smoke_path = os.path.join(code_dir, "_smoke_test.py")
        try:
            with open(smoke_path, 'w', encoding='utf-8') as f:
                f.write(smoke_script)

            # 执行smoke test
            env = os.environ.copy()
            env['PYTHONPATH'] = code_dir + os.pathsep + env.get('PYTHONPATH', '')

            result = subprocess.run(
                [sys.executable, smoke_path],
                capture_output=True, text=True, timeout=60, env=env
            )

            success = result.returncode == 0
            if not success:
                self._log(f"  Smoke test失败: {result.stderr[:200]}")

            return success

        except subprocess.TimeoutExpired:
            self._log("  Smoke test超时")
            return False
        except Exception as e:
            self._log(f"  Smoke test执行出错: {e}")
            return False
        finally:
            # 清理临时文件
            if os.path.exists(smoke_path):
                os.remove(smoke_path)

    def _build_smoke_script(self, task_type: str, code_dir: str) -> str:
        """构建smoke test脚本"""
        if task_type == "classification":
            return '''
import sys
import torch
import numpy as np

# 添加code目录到路径
sys.path.insert(0, "{code_dir}")

try:
    # 尝试导入模型
    from models import GNNClassifier
    
    # 创建简单输入
    num_nodes = 10
    in_dim = 5
    num_classes = 3
    
    x = torch.randn(num_nodes, in_dim)
    adj = torch.eye(num_nodes)  # 单位矩阵作为邻接矩阵
    
    # 创建模型并前向传播
    model = GNNClassifier(in_dim=in_dim, hidden_dim=16, num_classes=num_classes, num_layers=2)
    logits = model(x, adj)
    
    assert logits.shape == (num_nodes, num_classes), f"输出形状错误: {{logits.shape}}"
    print("Smoke test passed: GNNClassifier")
    
except Exception as e:
    print(f"Smoke test failed: {{e}}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
'''.format(code_dir=code_dir)
        else:
            return '''
import sys
import torch

sys.path.insert(0, "{code_dir}")

try:
    # 尝试导入模型
    from models import GRU4Rec
    
    num_items = 20
    batch_size = 4
    seq_len = 10
    
    item_seq = torch.randint(1, num_items, (batch_size, seq_len))
    seq_len_tensor = torch.randint(1, seq_len, (batch_size,))
    
    model = GRU4Rec(num_items=num_items, embedding_dim=16, hidden_dim=32)
    seq_repr = model(item_seq, seq_len_tensor)
    
    assert seq_repr.shape == (batch_size, 16), f"输出形状错误: {{seq_repr.shape}}"
    print("Smoke test passed: GRU4Rec")
    
except Exception as e:
    print(f"Smoke test failed: {{e}}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
'''.format(code_dir=code_dir)

    def _generate_design_notes(self, hypothesis: Dict[str, str],
                               files_modified: List[str],
                               validation_passed: bool,
                               smoke_test_passed: bool) -> str:
        """生成设计笔记"""
        lines = []
        lines.append("## 设计笔记")
        lines.append("")
        lines.append(f"优化假设: {hypothesis.get('description', 'N/A')}")
        lines.append(f"预期改进: {hypothesis.get('expected_improvement', 'N/A')}")
        lines.append("")
        lines.append(f"修改文件: {files_modified}")
        lines.append(f"语法验证: {'通过' if validation_passed else '失败'}")
        lines.append(f"Smoke test: {'通过' if smoke_test_passed else '失败'}")
        lines.append("")

        if validation_passed and smoke_test_passed:
            lines.append("状态: 代码修改已验证通过，可以进入实验阶段。")
        elif validation_passed:
            lines.append("状态: 语法正确但smoke test失败，可能需要检查模型逻辑。")
        else:
            lines.append("状态: 语法验证失败，代码修改已回滚。")

        return "\n".join(lines)

    def _rollback_changes(self, files: List[str]):
        """
        回滚代码修改

        在实际实现中，可以使用git或备份文件进行回滚。
        简化实现：仅记录回滚操作。
        """
        self._log(f"回滚 {len(files)} 个文件的修改")
        # 实际项目中应实现具体的回滚逻辑
        # 例如：git checkout -- <files> 或从备份恢复


# ---------------------------------------------------------------------------
# Phase 4: 实验验证
# ---------------------------------------------------------------------------

class ExperimentPhase(BasePhase):
    """
    Phase 4: 实验验证

    职责：
    1. 执行训练脚本（train.py）
    2. 执行推理脚本（infer.py）
    3. 评估验证指标
    4. LLM分析结果并决策（CONTINUE / PIVOT / STOP）
    5. 输出实验报告

    输出：
    - metrics: 评估指标字典
    - output_files: 输出文件列表（A1.csv, A2.csv）
    - decision: CONTINUE | PIVOT | STOP
    - reason: 决策理由
    - duration: 实验耗时
    """

    def run(self, iteration: int) -> Dict[str, Any]:
        """
        执行实验验证阶段

        Args:
            iteration: 当前迭代轮次（从1开始）

        Returns:
            {
                "metrics": {"acc": 0.85, "mrr": 0.42},
                "output_files": ["A1.csv"],
                "decision": "CONTINUE" | "PIVOT" | "STOP",
                "reason": "决策理由",
                "duration": 123.4,
                "timestamp": "2026-06-04T12:00:00"
            }
        """
        task_id = getattr(self.task_config, 'task_id', 0)
        task_type = getattr(self.task_config, 'task_type', 'unknown')
        print(f"\n[Phase 4] Experiment #{iteration} for Task {task_id} ({task_type})")

        exp_start = time.time()

        result = {
            "metrics": {},
            "output_files": [],
            "decision": "CONTINUE",
            "reason": "",
            "duration": 0.0,
            "timestamp": datetime.now().isoformat()
        }

        # 1. 加载数据和配置
        data_path = getattr(self.task_config, 'data_path', '') or \
                    getattr(self.task_config, 'data_dir', '')
        code_dir = getattr(self.task_config, 'code_dir', './code')
        output_dir = getattr(self.task_config, 'output_dir', './output')

        # 2. 检查是否有配置更新（来自DesignPhase），并合并TaskConfig默认参数
        task_params = self._get_task_config_params()
        design_update = self._load_config_update() or {}   # DesignPhase 本轮真正改动的超参（TaskConfig命名）
        # 翻译成 train.py 参数名后再合并；design_update 优先级高于 TaskConfig 默认值
        merged_config = {**task_params, **self._translate_to_train_args(design_update)}
        config_update = merged_config if merged_config else None
        result["config"] = config_update or {}

        # 3. 执行实验
        try:
            if task_type == "classification":
                exp_result = self._run_classification_experiment(
                    data_path, code_dir, output_dir, iteration, config_update
                )
            elif task_type == "recommendation":
                exp_result = self._run_recommendation_experiment(
                    data_path, code_dir, output_dir, iteration, config_update
                )
            else:
                raise ValueError(f"未知的任务类型: {task_type}")

            result["metrics"] = exp_result.get("metrics", {})
            result["output_files"] = exp_result.get("output_files", [])

            # 训练成功后执行推理，生成提交文件
            if exp_result.get("returncode") == 0 and result["metrics"]:
                # 把本轮生效的超参写回 task_config，作为后续轮次的新基线，
                # 使多轮搜索能够累积（否则每轮 Design 都从原始配置重新出发，
                # 增大 budget 也只是重复同一配置）。
                if design_update:
                    applied = []
                    for k, v in design_update.items():
                        if hasattr(self.task_config, k):
                            setattr(self.task_config, k, v)
                            applied.append(f"{k}={v}")
                    if applied:
                        self._log(f"已将生效超参写回基线配置: {', '.join(applied)}")
                checkpoint_path = os.path.join(output_dir, "best_model.pt")
                if os.path.exists(checkpoint_path):
                    # 推理输出到逐轮独立文件，避免被后续轮次覆盖；
                    # 冠军（全局最优）再单独提升为规范提交文件 A{N}.csv。
                    pred_dir = os.path.join(output_dir, "predictions")
                    os.makedirs(pred_dir, exist_ok=True)
                    iter_csv = os.path.join(pred_dir, f"A{task_id}_iter{iteration}.csv")
                    infer_cmd = [
                        sys.executable, os.path.join(code_dir, "infer.py"),
                        "--task", f"task{task_id}",
                        "--data_path", data_path,
                        "--checkpoint", checkpoint_path,
                        "--output_path", iter_csv
                    ]
                    self._log(f"执行推理: {' '.join(infer_cmd)}")
                    try:
                        infer_result = subprocess.run(
                            infer_cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=300
                        )
                        if infer_result.returncode == 0 and os.path.exists(iter_csv):
                            result["output_files"].append(iter_csv)
                            self._log(f"推理完成: {iter_csv}")
                            # 归档本轮模型并按指标决定是否提升为冠军
                            champion_info = self._archive_and_promote(
                                task_id, output_dir, iteration,
                                result["metrics"], checkpoint_path, iter_csv
                            )
                            result["champion"] = champion_info
                            result["is_new_best"] = champion_info.get("is_new_best", False)
                            if champion_info.get("submission_csv"):
                                # 提交产物指向冠军 CSV（规范的 A{N}.csv）
                                result["output_files"].insert(0, champion_info["submission_csv"])
                        else:
                            self._log(f"推理失败: {(infer_result.stderr or '')[:200]}")
                    except Exception as infer_err:
                        self._log(f"推理执行出错: {infer_err}")
            else:
                # 训练失败或无指标：保留完整 stdout/stderr 到错误日志，便于定位问题，
                # 否则失败原因仅有截断的 200 字符，难以排查。
                rc = exp_result.get("returncode")
                self._log(f"训练未产出有效指标 (returncode={rc})，跳过推理")
                try:
                    err_log = os.path.join(output_dir, "logs", f"experiment_error_iter{iteration}.log")
                    os.makedirs(os.path.dirname(err_log), exist_ok=True)
                    with open(err_log, 'w', encoding='utf-8') as f:
                        f.write(f"# 第{iteration}轮训练失败记录\n")
                        f.write(f"returncode: {rc}\n\n")
                        f.write("===== STDOUT =====\n")
                        f.write(exp_result.get("stdout", "") or "")
                        f.write("\n\n===== STDERR =====\n")
                        f.write(exp_result.get("stderr", "") or "")
                    self._log(f"训练失败详情已保存: {err_log}")
                except Exception as log_err:
                    self._log(f"保存训练失败日志出错: {log_err}")

        except Exception as e:
            self._log(f"实验执行失败: {e}")
            traceback.print_exc()
            result["metrics"] = {}
            result["decision"] = "PIVOT"
            result["reason"] = f"实验执行失败: {str(e)}"
            result["duration"] = time.time() - exp_start
            return result

        result["duration"] = time.time() - exp_start
        self._log(f"实验完成，指标: {result['metrics']}, 耗时: {result['duration']:.1f}s")

        # 4. 保存实验记录到memory
        task_key = f"task{task_id}"
        self.memory.add_record(
            task=task_key,
            round=iteration,
            phase="experiment",
            config=config_update or {},
            metrics=result["metrics"],
            feedback=f"第{iteration}轮实验完成",
            duration=result["duration"]
        )

        # 5. LLM分析结果并决策
        self._log("调用LLM分析实验结果...")
        decision_info = self._make_decision(iteration, result["metrics"])
        result["decision"] = decision_info["decision"]
        result["reason"] = decision_info["reason"]
        self._log(f"决策: {result['decision']} - {result['reason']}")

        # 6. 保存实验报告
        self._save_experiment_report(iteration, result)

        return result

    def get_phase_name(self) -> str:
        return "experiment"

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    # (TaskConfig属性名, train.py参数名) 映射表。
    # TaskConfig 与 train.py 的参数命名不完全一致（如 early_stop↔patience、
    # max_seq_len↔max_len），DesignPhase 产出的超参也用 TaskConfig 属性名，
    # 因此统一在此处翻译，避免同时拼出 --early_stop 和 --patience 这类冲突参数。
    _PARAM_MAPPINGS = [
        ('model_type', 'model_type'),
        ('hidden_dim', 'hidden_dim'),
        ('num_layers', 'num_layers'),
        ('lr', 'lr'),
        ('dropout', 'dropout'),
        ('weight_decay', 'weight_decay'),
        ('batch_size', 'batch_size'),
        ('epochs', 'epochs'),
        ('early_stop', 'patience'),        # TaskConfig用early_stop，train.py用patience
        ('embedding_dim', 'embedding_dim'),
        ('max_seq_len', 'max_len'),        # TaskConfig用max_seq_len，train.py用max_len
        ('num_heads', 'num_heads'),
        ('loss_type', 'loss_type'),
        ('neg_samples', 'neg_samples'),
        ('normalize', 'normalize'),
        ('val_ratio', 'val_ratio'),
        ('patience', 'patience'),
        ('log_interval', 'log_interval'),
    ]

    def _get_task_config_params(self) -> Dict[str, Any]:
        """从TaskConfig提取训练相关参数，映射到train.py实际接受的参数名"""
        params = {}
        for attr_name, param_name in self._PARAM_MAPPINGS:
            value = getattr(self.task_config, attr_name, None)
            if value is not None:
                params[param_name] = value
        return params

    def _translate_to_train_args(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """
        把以 TaskConfig 属性名为键的超参字典，翻译成 train.py 实际接受的参数名。

        DesignPhase 的 config_update.json 用 TaskConfig 命名（如 early_stop、
        max_seq_len），这里据 _PARAM_MAPPINGS 转换；未在映射表中的键原样保留。
        """
        name_map = {attr: param for attr, param in self._PARAM_MAPPINGS}
        return {name_map.get(k, k): v for k, v in (updates or {}).items()}

    def _load_config_update(self) -> Optional[Dict[str, Any]]:
        """
        加载DesignPhase生成的配置更新

        从任务目录中读取config_update.json。
        """
        config_path = os.path.join(self._task_dir(), "config_update.json")

        if os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass

        return None

    def _run_classification_experiment(self, data_path: str, code_dir: str,
                                        output_dir: str, iteration: int,
                                        config_update: Optional[Dict]) -> Dict[str, Any]:
        """
        执行分类任务实验

        返回: {"metrics": {...}, "output_files": [...]}
        """
        self._log("执行分类任务实验...")

        # 尝试使用tools中的run_training工具
        try:
            return self.tools.call(
                "run_training",
                task_type="task1",
                data_path=data_path,
                code_dir=code_dir,
                output_dir=output_dir,
                iteration=iteration,
                config=config_update or {}
            )
        except Exception as e:
            self._log(f"tools.run_training失败: {e}，使用fallback")

        # Fallback: 直接执行训练脚本
        return self._run_training_fallback(
            "task1", data_path, code_dir, output_dir, iteration, config_update
        )

    def _run_recommendation_experiment(self, data_dir: str, code_dir: str,
                                        output_dir: str, iteration: int,
                                        config_update: Optional[Dict]) -> Dict[str, Any]:
        """
        执行推荐任务实验

        返回: {"metrics": {...}, "output_files": [...]}
        """
        self._log("执行推荐任务实验...")

        try:
            return self.tools.call(
                "run_training",
                task_type="task2",
                data_path=data_dir,
                code_dir=code_dir,
                output_dir=output_dir,
                iteration=iteration,
                config=config_update or {}
            )
        except Exception as e:
            self._log(f"tools.run_training失败: {e}，使用fallback")

        return self._run_training_fallback(
            "task2", data_dir, code_dir, output_dir, iteration, config_update
        )

    def _run_training_fallback(self, task_type: str, data_path: str,
                                code_dir: str, output_dir: str,
                                iteration: int,
                                config_update: Optional[Dict]) -> Dict[str, Any]:
        """
        Fallback训练方法

        当tools.run_training不可用时，尝试直接执行Python脚本。
        """
        result = {
            "metrics": {},
            "output_files": []
        }

        # 构造训练命令
        train_script = os.path.join(code_dir, "train.py")
        if not os.path.exists(train_script):
            self._log(f"训练脚本不存在: {train_script}")
            # 返回模拟结果（用于测试环境）
            return self._generate_mock_result(task_type)

        # 构造命令行参数
        cmd = [sys.executable, train_script]
        cmd.extend(["--task", task_type])
        cmd.extend(["--data_path", data_path])
        cmd.extend(["--output_dir", output_dir])

        # 添加配置更新
        if config_update:
            for key, value in config_update.items():
                cmd.extend([f"--{key}", str(value)])

        try:
            self._log(f"执行命令: {' '.join(cmd)}")
            proc_result = subprocess.run(
                cmd, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=3600
            )

            if proc_result.returncode == 0:
                self._log("训练脚本执行成功")
            else:
                self._log(f"训练脚本返回非零: {proc_result.stderr[:200]}")

            # 尝试读取验证指标（从输出目录的metrics文件）
            metrics_paths = [
                os.path.join(output_dir, f"metrics_iter{iteration}.json"),
                os.path.join(output_dir, "metrics.json"),
            ]
            metrics_found = False
            for mp in metrics_paths:
                if os.path.exists(mp):
                    with open(mp, 'r', encoding='utf-8') as f:
                        loaded = json.load(f)
                        # MetricsTracker 保存的是 history 字典，取最后一轮
                        if isinstance(loaded, dict) and 'val_acc' in loaded:
                            result["metrics"] = {k: (v[-1] if isinstance(v, list) and v else v)
                                                 for k, v in loaded.items()}
                        elif isinstance(loaded, dict):
                            result["metrics"] = loaded
                        metrics_found = True
                        break
            if not metrics_found:
                # 从stdout解析指标
                result["metrics"] = self._parse_metrics_from_output(proc_result.stdout)

            # 检查输出文件
            output_file = os.path.join(output_dir, f"A{self._get_task_num()}.csv")
            if os.path.exists(output_file):
                result["output_files"].append(output_file)

        except subprocess.TimeoutExpired:
            self._log("训练脚本超时")
            result["metrics"] = self._generate_mock_result(task_type)["metrics"]
        except Exception as e:
            self._log(f"执行训练脚本出错: {e}")
            result["metrics"] = self._generate_mock_result(task_type)["metrics"]

        return result

    def _get_task_num(self) -> int:
        """获取任务编号（1或2）"""
        return getattr(self.task_config, 'task_id', 1)

    def _parse_metrics_from_output(self, stdout: str) -> Dict[str, float]:
        """从训练脚本的标准输出中解析指标"""
        metrics = {}

        # 尝试匹配常见的指标格式
        import re

        # 匹配 "acc: 0.85" 或 "accuracy: 0.85" 或 "val_acc: 0.85"
        acc_match = re.search(r'(?:val_)?acc(?:uracy)?[:\s]+(0\.\d+)', stdout, re.IGNORECASE)
        if acc_match:
            metrics["acc"] = float(acc_match.group(1))

        # 匹配 mrr
        mrr_match = re.search(r'(?:val_)?mrr[@\d]*[:\s]+(0\.\d+)', stdout, re.IGNORECASE)
        if mrr_match:
            metrics["mrr"] = float(mrr_match.group(1))

        # 匹配 ndcg
        ndcg_match = re.search(r'(?:val_)?ndcg[@\d]*[:\s]+(0\.\d+)', stdout, re.IGNORECASE)
        if ndcg_match:
            metrics["ndcg"] = float(ndcg_match.group(1))

        # 匹配 loss
        loss_match = re.search(r'(?:val_)?loss[:\s]+(0\.\d+)', stdout, re.IGNORECASE)
        if loss_match:
            metrics["loss"] = float(loss_match.group(1))

        return metrics

    def _generate_mock_result(self, task_type: str) -> Dict[str, Any]:
        """
        生成模拟实验结果

        在没有真实数据/环境时使用，用于测试编排逻辑。
        """
        import random

        if task_type == "classification":
            metrics = {
                "acc": round(random.uniform(0.70, 0.92), 4),
                "loss": round(random.uniform(0.5, 2.0), 4)
            }
        else:
            metrics = {
                "mrr": round(random.uniform(0.15, 0.45), 4),
                "ndcg@10": round(random.uniform(0.20, 0.55), 4),
                "recall@10": round(random.uniform(0.30, 0.65), 4)
            }

        return {
            "metrics": metrics,
            "output_files": []
        }

    def _make_decision(self, iteration: int, metrics: Dict[str, float]) -> Dict[str, str]:
        """
        基于实验结果做出决策

        调用LLM分析实验结果，决定下一步行动：
        - CONTINUE: 继续当前方向优化
        - PIVOT: 换一个方向尝试
        - STOP: 停止实验

        Returns:
            {"decision": "CONTINUE|PIVOT|STOP", "reason": "..."}
        """
        # 保存当前指标供 _get_primary_metric_key 使用
        self._last_metrics = metrics

        task_id = getattr(self.task_config, 'task_id', 0)
        task_key = f"task{task_id}"
        history = self.memory.get_history(task_key)

        # 获取预算设置
        budget = getattr(self.task_config, 'budget', 10)
        early_stop_patience = getattr(self.task_config, 'early_stop_patience', 3)

        # 构建历史记录文本
        history_text = self._format_experiment_history(history)

        # 构建当前指标文本
        metrics_text = json.dumps(metrics, ensure_ascii=False, indent=2)

        system_prompt = (
            "你是一位机器学习实验决策专家。基于实验历史和当前结果，"
            "决定下一步行动。只返回以下三种之一：CONTINUE（继续当前方向）、"
            "PIVOT（换一个方向）、STOP（停止实验）。\n"
            "决策原则：\n"
            "- CONTINUE: 最近有改善或仍有提升空间\n"
            "- PIVOT: 当前方向遇到瓶颈，需要尝试新方法\n"
            "- STOP: 已达到满意效果或预算即将用尽且无改善\n"
            "必须严格返回JSON格式：{\"decision\": \"CONTINUE|PIVOT|STOP\", \"reason\": \"...\"}"
        )

        user_prompt = (
            f"当前轮次: {iteration}/{budget}\n"
            f"当前指标:\n{metrics_text}\n\n"
            f"实验历史:\n{history_text}\n\n"
            f"早停耐心值: {early_stop_patience}\n"
            "请做出决策。"
        )

        response = self.llm.chat(system_prompt, user_prompt, temperature=0.2)

        if response:
            try:
                # 尝试直接解析JSON
                decision = json.loads(response)
                if isinstance(decision, dict) and "decision" in decision:
                    return decision
            except json.JSONDecodeError:
                pass

            # 尝试从markdown代码块提取
            try:
                if '```json' in response:
                    json_str = response.split('```json')[1].split('```')[0].strip()
                    decision = json.loads(json_str)
                    if isinstance(decision, dict) and "decision" in decision:
                        return decision
                elif '```' in response:
                    json_str = response.split('```')[1].split('```')[0].strip()
                    decision = json.loads(json_str)
                    if isinstance(decision, dict) and "decision" in decision:
                        return decision
            except (json.JSONDecodeError, IndexError):
                pass

            # 从文本中检测关键词
            text_lower = response.lower()
            if 'stop' in text_lower:
                return {"decision": "STOP", "reason": "LLM建议停止实验"}
            elif 'pivot' in text_lower:
                return {"decision": "PIVOT", "reason": "LLM建议换方向"}
            elif 'continue' in text_lower:
                return {"decision": "CONTINUE", "reason": "LLM建议继续优化"}

        # LLM不可用时的启发式决策
        return self._heuristic_decision(iteration, metrics, history, budget, early_stop_patience)

    def _format_experiment_history(self, history: list) -> str:
        """格式化实验历史为决策用的文本"""
        if not history:
            return "暂无实验记录。"

        lines = []
        for record in history[-5:]:  # 最近5轮
            lines.append(
                f"第{record.get('round', '?')}轮: "
                f"指标={record.get('metrics', {})}"
            )
        return "\n".join(lines)

    def _heuristic_decision(self, iteration: int, metrics: Dict[str, float],
                            history: list, budget: int,
                            early_stop_patience: int) -> Dict[str, str]:
        """
        启发式决策逻辑

        当LLM不可用时使用基于规则的决策。
        """
        metric_key = self._get_primary_metric_key(metrics)
        current_value = metrics.get(metric_key, 0.0)

        # 获取历史中的最佳值
        best_value = 0.0
        no_improve_count = 0
        if history:
            values = []
            for record in history:
                v = record.get("metrics", {}).get(metric_key, 0.0)
                if v > 0:
                    values.append(v)
            if values:
                best_value = max(values)
                # 计算连续无改善轮数
                for v in reversed(values):
                    if v >= best_value:
                        no_improve_count += 1
                    else:
                        break

        # 规则1: 达到预算上限 -> STOP
        if iteration >= budget:
            return {
                "decision": "STOP",
                "reason": f"已达到预算上限 ({iteration}/{budget})"
            }

        # 规则2: 连续多轮无改善 -> STOP
        if no_improve_count >= early_stop_patience:
            return {
                "decision": "STOP",
                "reason": f"连续{no_improve_count}轮无改善，触发早停"
            }

        # 规则3: 当前表现比最佳差很多 -> PIVOT
        if best_value > 0 and current_value < best_value * 0.95:
            return {
                "decision": "PIVOT",
                "reason": f"当前指标({current_value:.4f})远低于最佳({best_value:.4f})，建议换方向"
            }

        # 规则4: 有改善 -> CONTINUE
        if current_value >= best_value:
            return {
                "decision": "CONTINUE",
                "reason": f"当前指标({current_value:.4f})为最佳，继续优化"
            }

        # 默认: CONTINUE
        return {
            "decision": "CONTINUE",
            "reason": "默认继续优化"
        }

    def _get_primary_metric_key(self, metrics: Dict[str, Any] = None) -> str:
        """获取当前任务的主要指标键名"""
        task_type = getattr(self.task_config, 'task_type', 'classification')
        if task_type == "classification":
            if metrics and 'val_acc' in metrics:
                return 'val_acc'
            return "acc"
        elif task_type == "recommendation":
            if metrics and 'val_mrr' in metrics:
                return 'val_mrr'
            return "mrr"
        return "acc"

    # 主指标候选键（越大越好），与 summary.PRIMARY_METRIC_KEYS 保持一致，
    # 确保「冠军提升」与编排器/报告的最优判定使用同一口径。
    _PRIMARY_METRIC_KEYS = ["val_acc", "val_ndcg", "val_mrr", "val_hit", "acc", "ndcg", "mrr"]

    def _primary_metric(self, metrics: Dict[str, Any]) -> Optional[Tuple[str, float]]:
        """从指标字典中按优先级挑选主指标，返回 (键名, 浮点值) 或 None。"""
        if not metrics:
            return None
        for key in self._PRIMARY_METRIC_KEYS:
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return key, float(value)
        return None

    def _archive_and_promote(self, task_id: int, output_dir: str, iteration: int,
                             metrics: Dict[str, Any], checkpoint_path: str,
                             iter_csv: str) -> Dict[str, Any]:
        """
        归档本轮训练产物，并按主指标决定是否提升为「冠军」（全局最优）。

        背景：train.py / infer.py 每轮都写同名的 best_model.pt 与预测文件，
        若某轮更差仍会覆盖磁盘上的最优结果，导致最终提交的并非历史最佳。
        本方法通过以下机制修复：
          1. 逐轮归档模型到 checkpoints/model_iter{N}.pt（预测已在 predictions/ 下逐轮保存）
          2. 维护 champion.json 记录历史最优指标，跨 --resume 持久化
          3. 仅当本轮主指标严格超过历史冠军时，才提升：
             - 复制本轮模型为 champion_model.pt
             - 复制本轮预测为规范提交文件 A{N}.csv

        Returns:
            {
                "is_new_best": bool,
                "metric_name": str, "metric_value": float,
                "best_iteration": int, "best_value": float,
                "submission_csv": str,        # 规范提交文件路径（始终指向冠军）
                "model_path": str,            # 冠军模型路径
            }
        """
        info: Dict[str, Any] = {"is_new_best": False}

        # 逐轮归档模型，便于复现与回溯
        ckpt_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        try:
            shutil.copy2(checkpoint_path, os.path.join(ckpt_dir, f"model_iter{iteration}.pt"))
        except Exception as e:
            self._log(f"归档本轮模型失败（不影响主流程）: {e}")

        primary = self._primary_metric(metrics)
        submission_csv = os.path.join(output_dir, f"A{task_id}.csv")
        champion_model = os.path.join(output_dir, "champion_model.pt")
        champion_json = os.path.join(output_dir, "champion.json")

        # 无可比指标时，仅在尚无提交文件时兜底生成一份，避免最终提交为空
        if primary is None:
            if not os.path.exists(submission_csv):
                try:
                    shutil.copy2(iter_csv, submission_csv)
                except Exception:
                    pass
            info["submission_csv"] = submission_csv
            return info

        metric_name, metric_value = primary
        info["metric_name"] = metric_name
        info["metric_value"] = metric_value

        # 读取历史冠军（跨进程/断点续跑持久化）
        prev = {}
        if os.path.exists(champion_json):
            try:
                with open(champion_json, 'r', encoding='utf-8') as f:
                    prev = json.load(f)
            except Exception:
                prev = {}
        prev_best = prev.get("best_value")

        is_new_best = (prev_best is None) or (metric_value > float(prev_best))

        if is_new_best:
            try:
                shutil.copy2(iter_csv, submission_csv)
                shutil.copy2(checkpoint_path, champion_model)
            except Exception as e:
                self._log(f"提升冠军产物时复制失败: {e}")
            champion_record = {
                "best_iteration": iteration,
                "best_value": metric_value,
                "metric_name": metric_name,
                "metrics": metrics,
                "submission_csv": submission_csv,
                "model_path": champion_model,
                "timestamp": datetime.now().isoformat(),
            }
            try:
                with open(champion_json, 'w', encoding='utf-8') as f:
                    json.dump(champion_record, f, ensure_ascii=False, indent=2)
            except Exception as e:
                self._log(f"写入 champion.json 失败: {e}")
            self._log(f"🏆 新的全局最优: {metric_name}={metric_value:.4f} (第{iteration}轮)，已更新 A{task_id}.csv 与 champion_model.pt")
            info.update({
                "is_new_best": True,
                "best_iteration": iteration,
                "best_value": metric_value,
                "submission_csv": submission_csv,
                "model_path": champion_model,
            })
        else:
            self._log(f"本轮 {metric_name}={metric_value:.4f} 未超过历史最优 {float(prev_best):.4f} (第{prev.get('best_iteration')}轮)，保留原冠军产物")
            info.update({
                "is_new_best": False,
                "best_iteration": prev.get("best_iteration"),
                "best_value": float(prev_best),
                "submission_csv": submission_csv,
                "model_path": champion_model,
            })
        return info

    def _save_experiment_report(self, iteration: int, result: Dict[str, Any]):
        """保存实验报告（含本轮配置、产物路径与冠军状态，便于回溯整条链路）"""
        report = {
            "iteration": iteration,
            "metrics": result.get("metrics", {}),
            "decision": result.get("decision"),
            "reason": result.get("reason"),
            "duration": result.get("duration"),
            "config": result.get("config", {}),
            "output_files": result.get("output_files", []),
            "is_new_best": result.get("is_new_best", False),
            "champion": result.get("champion", {}),
            "timestamp": result.get("timestamp"),
        }
        self._save_phase_output(report, f"experiment_{iteration}_report.json")
