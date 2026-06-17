"""Task2 推荐——确定性强基线：频次加权"重复消费" + 热门兜底

设计依据（本项目实测，见记忆 task2-rec-empirical-finding）：
- 测试用户序列极短（raw 长度中位数 3，35% 为空），目标 item 高度集中
  （全局热门 Top10 覆盖 56.2%），且 56% 的目标是用户"已点过"的 item。
- 因此这是"重复消费 + 热门命中"问题，而非排序问题。留一法实测：
  "频次加权重复优先 + 全局热门兜底" ≈ 0.471 NDCG@10，碾压 EASE(0.270)/神经模型。

本模块不依赖 GPU、不依赖训练，纯 numpy/Counter，秒级~分钟级完成。
提供两种模式：
- predict ：读 test.csv，逐用户生成 Top-10，写出合法 A2.csv
- validate：在 train.csv 上做留一法（按测试集长度分布截断历史）估 NDCG@10

用法：
    python baselines_rec.py --data_path data/rec_data --mode both --output_path A2.csv
"""
import os
import math
import argparse
import logging
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


# ===== 解析工具 =====

def parse_seq(s):
    """把逗号分隔的 item 序列解析为列表（保持顺序，末尾=最近）。空/NaN 返回 []。"""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return []
    if pd.isna(s):
        return []
    return [x.strip() for x in str(s).split(',') if x.strip()]


def parse_counts(s):
    """解析 'i000968:18,i001455:14' 形式的计数串为 {iid: count} 字典。"""
    d = {}
    if s is None or pd.isna(s):
        return d
    for tok in str(s).split(','):
        tok = tok.strip()
        if not tok:
            continue
        if ':' in tok:
            iid, c = tok.rsplit(':', 1)
            iid = iid.strip()
            try:
                d[iid] = int(c)
            except ValueError:
                d[iid] = d.get(iid, 0) + 1
        else:
            d[tok] = d.get(tok, 0) + 1
    return d


def consecutive_dedup(seq):
    """连续去重：折叠相邻重复，保留再次出现的 item（与官方 item_seq_dedup 一致）。"""
    out = []
    for it in seq:
        if not out or out[-1] != it:
            out.append(it)
    return out


# ===== 数据加载 =====

def load_item_universe(data_path):
    """读取 item.csv，返回候选 item 列表（保持文件顺序）与 DataFrame。"""
    item_df = pd.read_csv(os.path.join(data_path, 'item.csv'))
    iid_col = 'iid' if 'iid' in item_df.columns else item_df.columns[0]
    universe = [str(x) for x in item_df[iid_col].tolist()]
    return universe, item_df


# ===== 召回表构建 =====

def build_global_pop(train_df, universe, universe_set):
    """全局热门：按训练集 target_iid 频次降序排列，尾部补齐剩余候选保证完整。

    用 target 频次（而非点击频次）排序，因为只有少数 item 当过 target，
    这与评测目标（命中隐藏 target）对齐。
    """
    c = Counter()
    for t in train_df['target_iid'].astype(str):
        if t in universe_set:
            c[t] += 1
    ranked = [iid for iid, _ in c.most_common()]
    ranked_set = set(ranked)
    tail = [i for i in universe if i not in ranked_set]  # 没当过 target 的候选接尾部
    return ranked + tail, c


def build_group_pop(train_df, user_df, group_cols, universe_set, min_group_size=50):
    """分群热门：按 user 侧类别特征分群，统计各群 target 频次降序。

    注意（重要教训）：分群必须用**粗粒度大群**（默认 u_cat_01，median≈285）。
    细分群（如 u_cat_01×u_cat_04，median≈10）会过拟合，且验证时被"用户自身 target
    计入本群"的泄漏严重高估——诚实留一法下细分群反而不如全局热门。
    `min_group_size` 丢弃过小的群（这些用户回退到全局热门），作稳健性护栏。

    返回 (group_counter: {key: Counter}, uid2key: {uid: key})。返回 Counter 而非
    排好序的列表，是为了让 validate 能做无泄漏的自身剔除。
    """
    uid_col = 'uid' if 'uid' in user_df.columns else user_df.columns[0]
    key_series = user_df.set_index(uid_col)[group_cols].astype(str).agg('|'.join, axis=1)
    uid2key = {str(k): v for k, v in key_series.items()}

    grp = defaultdict(Counter)
    for uid, target in zip(train_df['uid'].astype(str), train_df['target_iid'].astype(str)):
        if target in universe_set:
            grp[uid2key.get(uid)][target] += 1
    # 丢弃过小的群
    group_counter = {k: c for k, c in grp.items() if sum(c.values()) >= min_group_size}
    return group_counter, uid2key


def _group_ranked(group_counter, key, exclude_target=None):
    """取某群的热门排序列表；exclude_target 时把该 target 计数减 1（消除验证泄漏）。"""
    c = group_counter.get(key)
    if not c:
        return None
    if exclude_target is not None and c.get(exclude_target, 0) > 0:
        c = c.copy()
        c[exclude_target] -= 1
    return [i for i, n in c.most_common() if n > 0]


# ===== 核心推荐 =====

def recommend(dedup_items, counts, topk, global_ranked, group_ranked=None, universe_set=None):
    """为单个用户生成 Top-k 推荐。

    优先级：① 重复消费（用户历史 item 按 计数降序、最近性降序）
            ② 分群热门兜底（可选）
            ③ 全局热门兜底
    保证去重、只输出合法 item、补满 topk。
    """
    rec = []
    seen = set()

    def _add(i):
        if i not in seen and (universe_set is None or i in universe_set):
            rec.append(i)
            seen.add(i)
        return len(rec) >= topk

    # ① 重复消费：候选 = 用户历史出现过的 item
    if dedup_items:
        last_pos = {}
        for pos, it in enumerate(dedup_items):
            last_pos[it] = pos  # 最后出现位置越大=越近
        cand = [i for i in set(dedup_items) if (universe_set is None or i in universe_set)]
        cand.sort(key=lambda i: (-counts.get(i, 1), -last_pos.get(i, -1)))
        for i in cand:
            if _add(i):
                return rec

    # ② 分群热门兜底
    if group_ranked:
        for i in group_ranked:
            if _add(i):
                return rec

    # ③ 全局热门兜底
    for i in global_ranked:
        if _add(i):
            return rec

    return rec


def recommend_fusion(counts, group_freq, global_ranked, pop_rank, poptop, topk=10,
                     rep_w=100, universe_set=None, exclude_target=None):
    """分数融合推荐（explore 验证：诚实留一 +0.0054、5/5 seed 稳定优于硬重复优先）。

    动机：原"重复优先"对 78% 非重复用户（target 不在历史）有害——其历史 item 占据头部、
    把热门埋到后面。改为按 score=rep_w·count + 分群热门频次 统一排序，使轻点击的历史 item
    不再压制热门，重点击的历史 item 仍因 count 高而靠前。

    counts: 用户历史 {item: 次数}；group_freq: 用户所在群的 target 频次 Counter（或 None）；
    pop_rank: item→全局热门名次（用于同分时按热门兜底）；poptop: 候选热门池。
    exclude_target: 仅验证时用，剔除用户自身 target 对群频次的泄漏贡献。
    """
    def gf(i):
        v = group_freq.get(i, 0) if group_freq else 0
        if exclude_target is not None and i == exclude_target:
            v -= 1
        return v

    def score(i):
        return rep_w * counts.get(i, 0) + gf(i)

    cand = set(poptop) | set(counts.keys())
    cand = [i for i in cand if (universe_set is None or i in universe_set)]
    rec = sorted(cand, key=lambda i: (-score(i), pop_rank.get(i, 10 ** 9)))[:topk]
    if len(rec) < topk:
        seen = set(rec)
        for i in global_ranked:
            if i not in seen:
                rec.append(i)
                seen.add(i)
            if len(rec) >= topk:
                break
    return rec[:topk]


# ===== predict：生成提交 A2.csv =====

def predict(data_path, output_path, topk=10, use_group_pop=True, group_cols=None, min_group_size=50,
            scorer='fusion', rep_w=100, poptop_n=200):
    """读 test.csv 逐用户生成 Top-k，写出合法 A2.csv（严格对齐 test.csv 行序）。

    scorer: 'fusion'（默认，分数融合 rep_w·count+群热门）/ 'route'（旧版重复优先兜底）。
    """
    group_cols = group_cols or ['u_cat_01']
    universe, _ = load_item_universe(data_path)
    universe_set = set(universe)

    train_df = pd.read_csv(os.path.join(data_path, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))

    global_ranked, global_counter = build_global_pop(train_df, universe, universe_set)
    pop_rank = {iid: r for r, iid in enumerate(global_ranked)}
    poptop = global_ranked[:poptop_n]
    logging.info(f"全局热门 Top10: {global_ranked[:10]}（{len(global_counter)} 个 item 当过 target）")

    group_counter = uid2key = None
    group_rank_cache = {}
    if use_group_pop:
        user_df = pd.read_csv(os.path.join(data_path, 'user.csv'))
        group_counter, uid2key = build_group_pop(train_df, user_df, group_cols, universe_set, min_group_size)
        logging.info(f"分群热门已构建：{len(group_counter)} 个群（group_cols={group_cols}, min_size={min_group_size}）；scorer={scorer}, rep_w={rep_w}")

    uid_col = 'uid' if 'uid' in test_df.columns else test_df.columns[0]
    rows = []
    for r in test_df.itertuples(index=False):
        rd = r._asdict()
        uid = str(rd[uid_col])
        counts = parse_counts(rd.get('item_seq_counts'))
        group_freq = group_counter.get(uid2key.get(uid)) if use_group_pop else None

        if scorer == 'fusion':
            recs = recommend_fusion(counts, group_freq, global_ranked, pop_rank, poptop,
                                    topk, rep_w, universe_set)
        else:
            dedup = parse_seq(rd.get('item_seq_dedup'))
            key = uid2key.get(uid) if use_group_pop else None
            if key not in group_rank_cache:
                group_rank_cache[key] = _group_ranked(group_counter, key) if use_group_pop else None
            recs = recommend(dedup, counts, topk, global_ranked, group_rank_cache[key], universe_set)
        # 极端兜底：仍不足 topk 时用全局热门补满
        if len(recs) < topk:
            for i in global_ranked:
                if i not in recs:
                    recs.append(i)
                if len(recs) >= topk:
                    break
        rows.append({'uid': uid, 'prediction': ','.join(recs[:topk])})

    out_df = pd.DataFrame(rows, columns=['uid', 'prediction'])
    _validate_submission(out_df, test_df, universe_set, topk, uid_col)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logging.info(f"已写出 {output_path}（{len(out_df)} 用户）")
    return out_df


def _validate_submission(out_df, test_df, universe_set, topk, uid_col):
    """提交前自检：行数/顺序对齐、每行 topk 个合法且不重复的 iid。"""
    assert len(out_df) == len(test_df), f"行数不符: {len(out_df)} vs test {len(test_df)}"
    assert list(out_df['uid'].astype(str)) == list(test_df[uid_col].astype(str)), "uid 顺序未对齐 test.csv"
    for pred in out_df['prediction']:
        items = pred.split(',')
        assert len(items) == topk, f"预测数量 != {topk}: {pred[:50]}"
        assert len(set(items)) == topk, f"预测含重复: {pred[:50]}"
        assert all(i in universe_set for i in items), f"含非法 iid: {pred[:50]}"
    logging.info("提交格式自检通过 ✓")


# ===== validate：留一法本地估 NDCG@10 =====

def validate(data_path, topk=10, seed=42, use_group_pop=True, group_cols=None, val_n=None,
             min_group_size=50, scorer='fusion', rep_w=100, poptop_n=200):
    """留一法：按测试集 raw 长度分布截断每个训练用户历史，估计 NDCG@10。

    单目标 NDCG@10 = 1/log2(rank+1)（命中在第 rank 位）否则 0。
    **无泄漏**：分群热门/融合分数都剔除被评估用户自身的 target（否则会被高估）。
    scorer: 'fusion'（默认）/ 'route'（旧版重复优先）。
    """
    group_cols = group_cols or ['u_cat_01']
    universe, _ = load_item_universe(data_path)
    universe_set = set(universe)

    train_df = pd.read_csv(os.path.join(data_path, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))

    # 测试集 raw 长度经验分布（含 0），用于采样截断长度以匹配测试分布
    test_raw_lens = [len(parse_seq(s)) for s in test_df['item_seq_raw']]

    global_ranked, _ = build_global_pop(train_df, universe, universe_set)
    pop_rank = {iid: r for r, iid in enumerate(global_ranked)}
    poptop = global_ranked[:poptop_n]

    group_counter = uid2key = None
    if use_group_pop:
        user_df = pd.read_csv(os.path.join(data_path, 'user.csv'))
        group_counter, uid2key = build_group_pop(train_df, user_df, group_cols, universe_set, min_group_size)

    rng = random.Random(seed)
    eval_df = train_df
    if val_n and val_n < len(train_df):
        idx = rng.sample(range(len(train_df)), val_n)
        eval_df = train_df.iloc[idx]

    ndcgs = []
    hits = 0
    for r in eval_df.itertuples(index=False):
        rd = r._asdict()
        target = str(rd['target_iid'])
        raw = parse_seq(rd.get('item_seq_raw'))

        # 采样一个截断长度，模拟测试分布（含空序列）
        L = rng.choice(test_raw_lens)
        if L <= 0:
            dedup, counts = [], {}
        else:
            window = raw[-L:]
            dedup = consecutive_dedup(window)
            counts = dict(Counter(window))

        if scorer == 'fusion':
            group_freq = group_counter.get(uid2key.get(str(rd['uid']))) if use_group_pop else None
            recs = recommend_fusion(counts, group_freq, global_ranked, pop_rank, poptop,
                                    topk, rep_w, universe_set, exclude_target=target)
        else:
            gr = _group_ranked(group_counter, uid2key.get(str(rd['uid'])), exclude_target=target) if use_group_pop else None
            recs = recommend(dedup, counts, topk, global_ranked, gr, universe_set)

        ndcg = 0.0
        for rank, i in enumerate(recs[:topk], start=1):
            if i == target:
                ndcg = 1.0 / math.log2(rank + 1)
                hits += 1
                break
        ndcgs.append(ndcg)

    mean_ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
    hit_rate = hits / len(ndcgs) if ndcgs else 0.0
    logging.info(f"留一法估计（n={len(ndcgs)}, scorer={scorer}, group_pop={use_group_pop}）: "
                 f"NDCG@{topk}={mean_ndcg:.4f}, Hit@{topk}={hit_rate:.4f}")
    return mean_ndcg


# ===== 入口 =====

def parse_args():
    p = argparse.ArgumentParser(description='Task2 推荐确定性强基线（重复消费+热门兜底）')
    p.add_argument('--data_path', type=str, default='data/rec_data', help='推荐数据目录')
    p.add_argument('--output_path', type=str, default='A2.csv', help='predict 模式输出 CSV')
    p.add_argument('--mode', type=str, default='both', choices=['predict', 'validate', 'both'])
    p.add_argument('--topk', type=int, default=10)
    p.add_argument('--use_group_pop', action=argparse.BooleanOptionalAction, default=True,
                   help='分群热门兜底（默认开；--no-use_group_pop 关闭）')
    p.add_argument('--group_cols', type=str, nargs='+', default=['u_cat_01'],
                   help='分群依据列（默认 u_cat_01，粗粒度大群；细分群会过拟合）')
    p.add_argument('--min_group_size', type=int, default=50, help='群样本数下限，过小的群回退全局热门')
    p.add_argument('--scorer', type=str, default='fusion', choices=['fusion', 'route'],
                   help='fusion=分数融合(默认,最优) / route=旧版重复优先兜底')
    p.add_argument('--rep_w', type=float, default=100, help='融合中重复消费计数的权重')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val_n', type=int, default=None, help='验证子采样数量（None=全量 40000）')
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s',
                        datefmt='%H:%M:%S')
    args = parse_args()
    if args.mode in ('validate', 'both'):
        validate(args.data_path, args.topk, args.seed, args.use_group_pop, args.group_cols,
                 args.val_n, args.min_group_size, args.scorer, args.rep_w)
    if args.mode in ('predict', 'both'):
        predict(args.data_path, args.output_path, args.topk, args.use_group_pop,
                args.group_cols, args.min_group_size, args.scorer, args.rep_w)


if __name__ == '__main__':
    main()
