"""Task2 推荐——学习型条件流行度模型（explore 第二轮突破，held-out NDCG@10 ~0.47）。

设计依据（实测）：targets 由"重复消费 + 流行度"主导，经典个性化(CF/序列模型)压不过热门；
但一个**监督的 item-item 映射 + 用户特征 + 流行度 bias**（带测试式截断增强、全 softmax、
不屏蔽历史）能在 77.7% 非重复用户上显著超过热门，多 split 稳健 +0.042~0.048 → ~0.47。

模型：logits = Wii · log1p(历史计数向量) + Wu · onehot(user 8 类特征) + bias(log 流行度)
- Wii：item-item 条件转移（含对角→自重复），bias：流行度先验，Wu：用户群体偏好。
- 训练：CE 全 softmax over 全部 item；每 epoch 重采样截断长度（匹配测试 raw 长度分布，含空序列）。
- 推理：score = logits + repeat_boost·历史计数（boost=1 微调），取 Top-10，不屏蔽历史 item。

轻量(2156²≈4.6M 参数,<20MB)、GPU 几分钟、可复现。CPU 亦可（更慢）。

用法：
    python rec_cond_model.py --data_path data/rec_data --mode both --output_path A2.csv
"""
import os, sys, math, random, argparse, logging, time
import numpy as np, pandas as pd
from collections import Counter, defaultdict
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines_rec import parse_seq, load_item_universe


def _ndcg(rec, t, k=10):
    for r, i in enumerate(rec[:k], 1):
        if i == t:
            return 1.0 / math.log2(r + 1)
    return 0.0


class CondPopModel(nn.Module):
    """logits = Wii·log1p(hist) + Wu·user_onehot + bias(log流行度)。"""
    def __init__(self, n_items, uf_dim, bias_init, dropout=0.3):
        super().__init__()
        self.Wii = nn.Linear(n_items, n_items, bias=False)
        self.Wu = nn.Linear(uf_dim, n_items, bias=False)
        self.bias = nn.Parameter(torch.tensor(bias_init, dtype=torch.float32))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.Wii.weight)
        nn.init.zeros_(self.Wu.weight)

    def forward(self, hist, uf):
        return self.Wii(self.drop(hist)) + self.Wu(uf) + self.bias


def _build_user_feat(user_df):
    """user 8 个匿名类别特征 → one-hot 编码器。返回 (encode_fn, dim, uid->row)。"""
    ucols = [c for c in user_df.columns if c.startswith('u_cat')]
    offs = {}
    tot = 0
    for c in ucols:
        vals = sorted(user_df[c].dropna().unique().tolist())
        offs[c] = (tot, {v: i for i, v in enumerate(vals)})
        tot += len(vals)
    udict = {str(r['uid']): r for _, r in user_df.iterrows()}

    def encode(uid):
        v = np.zeros(tot, dtype=np.float32)
        row = udict.get(uid)
        if row is None:
            return v
        for c in ucols:
            base, m = offs[c]
            x = row.get(c)
            if x in m:
                v[base + m[x]] = 1.0
        return v
    return encode, tot, udict


def _load(data_path):
    universe, _ = load_item_universe(data_path)
    iid2col = {x: i for i, x in enumerate(universe)}
    train_df = pd.read_csv(os.path.join(data_path, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))
    user_df = pd.read_csv(os.path.join(data_path, 'user.csv'))
    test_raw_lens = [len(parse_seq(s)) for s in test_df['item_seq_raw']]
    return universe, iid2col, train_df, test_df, user_df, test_raw_lens


def _parse_train_users(train_df, iid2col):
    users = []
    for r in train_df.itertuples(index=False):
        raw = [iid2col[x] for x in parse_seq(r.item_seq_raw) if x in iid2col]
        t = iid2col.get(str(r.target_iid), -1)
        if t >= 0:
            users.append((str(r.uid), raw, t))
    return users


def _make_batch(subset, n_items, uf_dim, encode, uf_cache, test_raw_lens, seeded):
    r = random.Random(seeded)
    H = np.zeros((len(subset), n_items), dtype=np.float32)
    U = np.zeros((len(subset), uf_dim), dtype=np.float32)
    Y = np.zeros(len(subset), dtype=np.int64)
    HC = []
    for j, (uid, raw, t) in enumerate(subset):
        L = r.choice(test_raw_lens)
        w = raw[-L:] if L > 0 else []
        for it, c in Counter(w).items():
            H[j, it] = math.log1p(c)
        U[j] = uf_cache[uid]
        Y[j] = t
        HC.append(Counter(w))
    return torch.tensor(H), torch.tensor(U), torch.tensor(Y), HC


def train_model(data_path, epochs=40, lr=5e-3, wd=1e-5, dropout=0.3, batch=2048,
                seed=42, device=None, val_n=5000):
    """训练条件模型；val_n>0 时留出评测并打印 NDCG。返回 (model, 上下文 dict)。"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    universe, iid2col, train_df, test_df, user_df, test_raw_lens = _load(data_path)
    n_items = len(universe)
    encode, uf_dim, _ = _build_user_feat(user_df)
    users = _parse_train_users(train_df, iid2col)
    uf_cache = {uid: encode(uid) for uid, _, _ in users}

    rng = random.Random(seed)
    idx = list(range(len(users))); rng.shuffle(idx)
    val_u = [users[i] for i in idx[:val_n]] if val_n else []
    train_u = [users[i] for i in idx[val_n:]]

    gf = np.zeros(n_items)
    for _, _, t in train_u:
        gf[t] += 1
    bias_init = np.log(gf + 1.0)

    model = CondPopModel(n_items, uf_dim, bias_init, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss()

    vH = vU = None; vHC = None
    if val_u:
        vH, vU, _, vHC = _make_batch(val_u, n_items, uf_dim, encode, uf_cache, test_raw_lens, seed)
        vH, vU = vH.to(device), vU.to(device)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        H, U, Y, _ = _make_batch(train_u, n_items, uf_dim, encode, uf_cache, test_raw_lens, 1000 + ep)
        perm = torch.randperm(len(H))
        for b in range(0, len(H), batch):
            bi = perm[b:b + batch]
            opt.zero_grad()
            loss = lossf(model(H[bi].to(device), U[bi].to(device)), Y[bi].to(device))
            loss.backward(); opt.step()
        sched.step()
        if val_u and (ep % 10 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                lg = model(vH, vU).cpu().numpy()
            nd = []
            for j, (uid, raw, t) in enumerate(val_u):
                s = lg[j].copy()
                for it, c in vHC[j].items():
                    s[it] += 1.0 * c
                nd.append(_ndcg(list(np.argsort(-s)[:10]), t))
            logging.info(f"ep{ep} 留出 NDCG@10(+boost1)={np.mean(nd):.4f}  ({time.time()-t0:.0f}s)")

    ctx = dict(universe=universe, iid2col=iid2col, encode=encode, uf_dim=uf_dim,
               n_items=n_items, device=device)
    logging.info(f"训练完成，用时 {time.time()-t0:.0f}s（含留出评测）")
    return model, ctx


def predict(model, ctx, data_path, output_path, topk=10, repeat_boost=1.0, batch=512):
    """对 test.csv 全部用户打分，写出合法 A2.csv（对齐 test.csv 行序）。"""
    universe = ctx['universe']; iid2col = ctx['iid2col']; encode = ctx['encode']
    n_items = ctx['n_items']; device = ctx['device']
    test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))
    uid_col = 'uid' if 'uid' in test_df.columns else test_df.columns[0]

    model.eval()
    rows = []
    buf_uids, buf_H, buf_U, buf_cnt = [], [], [], []

    def flush():
        if not buf_uids:
            return
        H = torch.tensor(np.array(buf_H)).to(device)
        U = torch.tensor(np.array(buf_U)).to(device)
        with torch.no_grad():
            lg = model(H, U).cpu().numpy()
        for k, uid in enumerate(buf_uids):
            s = lg[k].copy()
            for it, c in buf_cnt[k].items():
                s[it] += repeat_boost * c
            top = np.argsort(-s)[:topk]
            rows.append({'uid': uid, 'prediction': ','.join(universe[i] for i in top)})
        buf_uids.clear(); buf_H.clear(); buf_U.clear(); buf_cnt.clear()

    for r in test_df.itertuples(index=False):
        rd = r._asdict()
        uid = str(rd[uid_col])
        seq = [iid2col[x] for x in parse_seq(rd.get('item_seq_raw')) if x in iid2col]
        cnt = Counter(seq)
        h = np.zeros(n_items, dtype=np.float32)
        for it, c in cnt.items():
            h[it] = math.log1p(c)
        buf_uids.append(uid); buf_H.append(h); buf_U.append(encode(uid)); buf_cnt.append(cnt)
        if len(buf_uids) >= batch:
            flush()
    flush()

    out_df = pd.DataFrame(rows, columns=['uid', 'prediction'])
    assert list(out_df['uid']) == list(test_df[uid_col].astype(str)), "uid 顺序未对齐"
    uset = set(universe)
    for p in out_df['prediction']:
        items = p.split(',')
        assert len(items) == topk and len(set(items)) == topk and all(i in uset for i in items)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logging.info(f"已写出 {output_path}（{len(out_df)} 用户，自检通过）")
    return out_df


def parse_args():
    p = argparse.ArgumentParser(description='Task2 学习型条件流行度模型')
    p.add_argument('--data_path', type=str, default='data/rec_data')
    p.add_argument('--output_path', type=str, default='A2.csv')
    p.add_argument('--mode', type=str, default='both', choices=['validate', 'predict', 'both'])
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=5e-3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--repeat_boost', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default=None)
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    args = parse_args()
    # validate 模式留出 5000 评测；predict/both 最终用全量训练
    val_n = 5000 if args.mode == 'validate' else (5000 if args.mode == 'both' else 0)
    model, ctx = train_model(args.data_path, args.epochs, args.lr, dropout=args.dropout,
                             seed=args.seed, device=args.device, val_n=val_n)
    if args.mode in ('predict', 'both'):
        if args.mode == 'both':
            # both：留出评测后再用全量重训一遍用于最终预测（不浪费验证集数据）
            logging.info("用全量数据重训用于最终预测...")
            model, ctx = train_model(args.data_path, args.epochs, args.lr, dropout=args.dropout,
                                     seed=args.seed, device=args.device, val_n=0)
        predict(model, ctx, args.data_path, args.output_path, repeat_boost=args.repeat_boost)


if __name__ == '__main__':
    main()
