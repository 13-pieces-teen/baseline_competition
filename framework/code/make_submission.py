"""提交打包与格式校验：把 A1.csv + A2.csv 校验后打包为 prediction.zip

赛题提交格式：
- A1.csv：表头 `test_idx,label`，仅两列；行需覆盖并对齐 .npz 的 test_idx；label 为合法整数类别。
- A2.csv：表头 `uid,prediction`；uid 对齐官方 test.csv（不增删/不重排）；
  prediction 为 10 个英文逗号分隔、去重、合法（∈ item.csv）的 iid。
- prediction.zip：包含 A1.csv 与 A2.csv。

任一校验不通过即报错退出，避免提交非法文件。

用法：
    python make_submission.py --a1 output/submission/A1.csv --a2 output/submission/A2.csv \
        --cls_data data/cls_data/A1.npz --rec_data data/rec_data \
        --out output/submission/prediction.zip
"""
import os
import argparse
import logging
import zipfile

import numpy as np
import pandas as pd


def validate_a1(a1_path, npz_path):
    """校验分类提交。返回 (行数, 类别数)。"""
    data = np.load(npz_path, allow_pickle=True)
    test_idx = list(np.asarray(data['test_idx']).tolist())
    num_classes = int(data['labels'][data['labels'] >= 0].max()) + 1

    df = pd.read_csv(a1_path)
    assert list(df.columns) == ['test_idx', 'label'], f"A1 表头须为 test_idx,label，实际 {list(df.columns)}"
    assert len(df) == len(test_idx), f"A1 行数 {len(df)} != test 节点数 {len(test_idx)}"
    assert list(df['test_idx'].astype(int)) == test_idx, "A1 test_idx 未对齐/重排"
    assert df['label'].dropna().apply(lambda x: float(x).is_integer()).all(), "A1 label 含非整数"
    assert df['label'].between(0, num_classes - 1).all(), f"A1 label 越界（合法 0..{num_classes-1}）"
    logging.info(f"A1 校验通过 ✓（{len(df)} 行, {num_classes} 类）")
    return len(df), num_classes


def validate_a2(a2_path, rec_dir, topk=10):
    """校验推荐提交。返回 行数。"""
    test_df = pd.read_csv(os.path.join(rec_dir, 'test.csv'))
    uid_col = 'uid' if 'uid' in test_df.columns else test_df.columns[0]
    test_uids = list(test_df[uid_col].astype(str))
    item_df = pd.read_csv(os.path.join(rec_dir, 'item.csv'))
    iid_col = 'iid' if 'iid' in item_df.columns else item_df.columns[0]
    universe = set(item_df[iid_col].astype(str))

    df = pd.read_csv(a2_path)
    assert list(df.columns) == ['uid', 'prediction'], f"A2 表头须为 uid,prediction，实际 {list(df.columns)}"
    assert len(df) == len(test_uids), f"A2 行数 {len(df)} != test 用户数 {len(test_uids)}"
    assert list(df['uid'].astype(str)) == test_uids, "A2 uid 未对齐/增删/重排"
    for i, pred in enumerate(df['prediction'].astype(str)):
        items = [x.strip() for x in pred.split(',') if x.strip()]
        assert len(items) == topk, f"第 {i} 行预测数 {len(items)} != {topk}"
        assert len(set(items)) == topk, f"第 {i} 行含重复 iid"
        illegal = [x for x in items if x not in universe]
        assert not illegal, f"第 {i} 行含非法 iid: {illegal[:3]}"
    logging.info(f"A2 校验通过 ✓（{len(df)} 用户, 各 {topk} 个合法去重 iid）")
    return len(df)


def make_zip(a1_path, a2_path, out_zip):
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(a1_path, arcname='A1.csv')
        zf.write(a2_path, arcname='A2.csv')
    size_kb = os.path.getsize(out_zip) / 1024
    logging.info(f"已打包 {out_zip}（{size_kb:.1f} KB，含 A1.csv + A2.csv）")


def parse_args():
    p = argparse.ArgumentParser(description='提交打包与格式校验')
    p.add_argument('--a1', type=str, default='output/submission/A1.csv')
    p.add_argument('--a2', type=str, default='output/submission/A2.csv')
    p.add_argument('--cls_data', type=str, default='data/cls_data/A1.npz')
    p.add_argument('--rec_data', type=str, default='data/rec_data')
    p.add_argument('--out', type=str, default='output/submission/prediction.zip')
    p.add_argument('--topk', type=int, default=10)
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s',
                        datefmt='%H:%M:%S')
    args = parse_args()
    validate_a1(args.a1, args.cls_data)
    validate_a2(args.a2, args.rec_data, args.topk)
    make_zip(args.a1, args.a2, args.out)
    logging.info("提交包就绪，可上传 A 榜。")


if __name__ == '__main__':
    main()
