"""Task1 图节点分类——确定性强基线：特征分类器 + Correct & Smooth

设计依据（本项目实测，见记忆 task1-cls-data-profile）：
- 20.3% 节点孤立、25.5% 测试节点无任何训练邻居 ⇒ **纯图方法对这批节点无能为力，
  必须有特征分类器兜底**（孤立节点在图传播下保持基模型预测，天然由特征模型负责）。
- 同质性 0.79（强）⇒ 连通节点用标签传播 / C&S 后处理强力涨分。
- 类别 17.7× 不平衡 ⇒ 验证须分层。

方法：行归一化特征 →（可选拼接 SGC 传播特征）→ LogisticRegression 基模型出概率 P →
Correct & Smooth（Huang et al., ICLR 2021）在 对称化+自环+对称归一化 的图上后处理 → argmax。
纯 sklearn + scipy + numpy，CPU 秒级，无新依赖、不依赖 GPU。

用法：
    python baselines_cls.py --data_path data/cls_data/A1.npz --mode both --output_path A1.csv
"""
import os
import sys
import math
import argparse
import logging

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import GraphDataset


# ===== 图预处理 =====

def build_sym_norm_adj(adj):
    """对称化 + 自环 + 对称归一化，返回 (S 归一化稀疏阵, A_bin 对称二值阵)。

    官方说明"不假设无向/对称/无自环"，故显式：A←二值化，A←A+Aᵀ（对称化），
    加自环，再 Â=D^{-1/2}(A)D^{-1/2}。A_bin 另返回，用于邻居/度分析。
    """
    A = adj.tocsr().astype(np.float64).copy()
    A.data[:] = 1.0                       # 二值化（忽略边权）
    A = A + A.T                           # 对称化
    A.data[:] = 1.0                       # 再二值化（互边变 2 → 1）
    A = A.tolil()
    A.setdiag(1.0)                        # 加自环
    A = A.tocsr()
    deg = np.asarray(A.sum(1)).flatten()
    dinv2 = np.zeros_like(deg)
    nz = deg > 0
    dinv2[nz] = np.power(deg[nz], -0.5)
    Dm = sp.diags(dinv2)
    S = (Dm @ A @ Dm).tocsr()
    # A_bin：对称二值（不含自环）用于"邻居"分析
    A_bin = adj.tocsr().astype(np.float64).copy()
    A_bin.data[:] = 1.0
    A_bin = A_bin + A_bin.T
    A_bin.data[:] = 1.0
    return S, A_bin


def row_normalize(features):
    """特征行归一化（与 datasets.preprocess_features 一致）。"""
    if sp.issparse(features):
        rowsum = np.asarray(features.sum(1)).flatten()
        rinv = np.zeros_like(rowsum)
        nz = rowsum > 0
        rinv[nz] = 1.0 / rowsum[nz]
        return sp.diags(rinv) @ features
    rowsum = features.sum(1, keepdims=True)
    rowsum[rowsum == 0] = 1.0
    return features / rowsum


def build_features(features, S, feat_prop=0):
    """行归一化特征；feat_prop>0 时拼接 SGC 风格的传播特征 [X, SX, S²X, ...]。"""
    Xn = row_normalize(features).tocsr() if sp.issparse(features) else row_normalize(features)
    if feat_prop <= 0:
        return Xn
    feats = [Xn]
    cur = Xn
    for _ in range(feat_prop):
        cur = (S @ cur).tocsr()
        feats.append(cur)
    return sp.hstack(feats).tocsr()


# ===== Correct & Smooth =====

def _propagate(S, Y0, alpha, niter):
    """标签/残差传播：Z ← (1-α)Y0 + α S Z，迭代 niter 次，Z(0)=Y0。"""
    Z = Y0.copy()
    for _ in range(niter):
        Z = (1.0 - alpha) * Y0 + alpha * (S @ Z)
    return Z


def correct_and_smooth(P, onehot, train_idx, S, alpha1=0.9, alpha2=0.8,
                       niter=50, do_correct=True):
    """C&S 后处理。do_correct=False 时退化为 Smooth-only（低标签率下常更稳）。"""
    N, C = P.shape
    Z = P.copy()

    if do_correct:
        E = np.zeros((N, C))
        E[train_idx] = onehot[train_idx] - P[train_idx]
        Ehat = _propagate(S, E, alpha1, niter)
        sigma = np.abs(E[train_idx]).sum() / max(len(train_idx), 1)   # autoscale
        scale = sigma / (np.abs(Ehat).sum(1, keepdims=True) + 1e-12)
        Z = P + scale * Ehat

    # Smooth：训练节点钳到真值后传播
    G = Z.copy()
    G[train_idx] = onehot[train_idx]
    Zs = _propagate(S, G, alpha2, niter)
    return Zs


# ===== 基模型 =====

def base_probs(X, labels, train_idx, num_classes, C_reg=1.0, seed=42):
    """LogisticRegression 基模型，在 train_idx 上拟合，返回全图概率 (N, num_classes)。"""
    clf = LogisticRegression(C=C_reg, max_iter=300, random_state=seed)
    clf.fit(X[train_idx], labels[train_idx])
    proba = clf.predict_proba(X)
    # 对齐到 0..num_classes-1（clf.classes_ 可能不含某些类）
    full = np.zeros((X.shape[0], num_classes))
    for j, cls in enumerate(clf.classes_):
        full[:, int(cls)] = proba[:, j]
    return full


def onehot_of(labels, idx, num_classes):
    oh = np.zeros((len(labels), num_classes))
    oh[idx, labels[idx]] = 1.0
    return oh


# ===== 评估 =====

def _acc(pred, labels, idx):
    return float((pred[idx] == labels[idx]).mean()) if len(idx) else float('nan')


def validate(data_path, val_ratio=0.2, seed=42, feat_prop=2, C_reg=1.0,
             alpha1=0.9, alpha2=0.8, niter=50):
    """分层留出验证，对比 base / smooth-only / 全 C&S，并报告 test-like 子集 Acc。"""
    data = GraphDataset.load(data_path)
    labels = data['labels'].astype(np.int64)
    num_classes = data['num_classes']
    tr_all = np.asarray(data['train_idx'])

    S, A_bin = build_sym_norm_adj(data['adj'])
    X = build_features(data['features'], S, feat_prop)

    # 分层划分（应对 17.7× 不平衡）
    tr, va = train_test_split(tr_all, test_size=val_ratio, random_state=seed,
                              stratify=labels[tr_all])
    onehot = onehot_of(labels, tr, num_classes)

    # 验证子集：度数 / 是否有"训练标注邻居"（train=tr，模拟测试节点难度）
    indptr, indices = A_bin.indptr, A_bin.indices
    tr_set = set(tr.tolist())
    deg = np.asarray((A_bin > 0).sum(1)).flatten()
    no_tr_neigh = np.array([
        not any(int(n) in tr_set for n in indices[indptr[v]:indptr[v + 1]])
        for v in va
    ])
    low_deg = deg[va] <= 2
    va_iso = va[no_tr_neigh]
    va_low = va[low_deg]

    P = base_probs(X, labels, tr, num_classes, C_reg, seed)
    variants = {
        'base(仅特征)': np.argmax(P, axis=1),
        'smooth-only': np.argmax(correct_and_smooth(P, onehot, tr, S, alpha1, alpha2, niter, do_correct=False), axis=1),
        'C&S(correct+smooth)': np.argmax(correct_and_smooth(P, onehot, tr, S, alpha1, alpha2, niter, do_correct=True), axis=1),
    }
    logging.info(f"feat_prop={feat_prop}, C={C_reg}, 验证集 {len(va)}（无训练邻居 {len(va_iso)}, 低度 {len(va_low)}）")
    best_name, best_acc = None, -1.0
    for name, pred in variants.items():
        a, ai, al = _acc(pred, labels, va), _acc(pred, labels, va_iso), _acc(pred, labels, va_low)
        logging.info(f"  {name:22s} Val Acc={a:.4f} | 无训练邻居={ai:.4f} | 低度={al:.4f}")
        if a > best_acc:
            best_acc, best_name = a, name
    logging.info(f"最佳变体: {best_name} (Val Acc={best_acc:.4f})")
    return best_name, best_acc


# ===== 预测 =====

def predict(data_path, output_path, feat_prop=2, C_reg=1.0,
            alpha1=0.9, alpha2=0.8, niter=50, do_correct=True, post='cs'):
    """在全部 train_idx 上拟合，C&S 后处理，对 test_idx 输出 A1.csv。"""
    import pandas as pd
    data = GraphDataset.load(data_path)
    labels = data['labels'].astype(np.int64)
    num_classes = data['num_classes']
    tr = np.asarray(data['train_idx'])
    te = np.asarray(data['test_idx'])

    S, _ = build_sym_norm_adj(data['adj'])
    X = build_features(data['features'], S, feat_prop)
    P = base_probs(X, labels, tr, num_classes, C_reg)
    onehot = onehot_of(labels, tr, num_classes)

    if post == 'base':
        Z = P
    else:
        Z = correct_and_smooth(P, onehot, tr, S, alpha1, alpha2, niter,
                               do_correct=(post == 'cs'))
    pred = np.argmax(Z, axis=1)

    out = pd.DataFrame({'test_idx': te, 'label': pred[te].astype(int)})
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out.to_csv(output_path, index=False)
    # 自检：行数对齐、label 合法
    assert len(out) == len(te), "行数与 test_idx 不符"
    assert out['label'].between(0, num_classes - 1).all(), "存在非法类别"
    logging.info(f"已写出 {output_path}（{len(out)} 行, post={post}）；预测类别分布: "
                 f"{dict(zip(*np.unique(pred[te], return_counts=True)))}")
    return out


# ===== 入口 =====

def parse_args():
    p = argparse.ArgumentParser(description='Task1 图节点分类确定性强基线（特征模型 + C&S）')
    p.add_argument('--data_path', type=str, default='data/cls_data/A1.npz')
    p.add_argument('--output_path', type=str, default='A1.csv')
    p.add_argument('--mode', type=str, default='both', choices=['predict', 'validate', 'both'])
    p.add_argument('--feat_prop', type=int, default=0,
                   help='拼接的 SGC 传播特征跳数（实测本数据特征近乎无效，默认 0；图结构是唯一信号）')
    p.add_argument('--C_reg', type=float, default=1.0, help='LogisticRegression 正则强度 C')
    p.add_argument('--alpha1', type=float, default=0.9, help='Correct 步传播系数')
    p.add_argument('--alpha2', type=float, default=0.8, help='Smooth 步传播系数')
    p.add_argument('--niter', type=int, default=50, help='传播迭代次数')
    p.add_argument('--post', type=str, default='cs', choices=['base', 'smooth', 'cs'],
                   help='后处理：base=无, smooth=仅平滑, cs=Correct&Smooth')
    p.add_argument('--val_ratio', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s',
                        datefmt='%H:%M:%S')
    args = parse_args()
    if args.mode in ('validate', 'both'):
        validate(args.data_path, args.val_ratio, args.seed, args.feat_prop, args.C_reg,
                 args.alpha1, args.alpha2, args.niter)
    if args.mode in ('predict', 'both'):
        predict(args.data_path, args.output_path, args.feat_prop, args.C_reg,
                args.alpha1, args.alpha2, args.niter, do_correct=True, post=args.post)


if __name__ == '__main__':
    main()
