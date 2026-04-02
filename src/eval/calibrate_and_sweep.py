# calibrate_and_sweep.py
import os, json, argparse, numpy as np, torch
import torch.nn.functional as F
from math import isfinite

# ---- import model & dataset from your training file ----
try:
    from test_LC_game_5 import (
        LCEpisodeDataset, LaneChangeGameDelta, to_device, split_indices
    )
except Exception as e:
    raise RuntimeError("请把本文件与 test_lc_game_delta.py 放在同一目录，或修改 import。") from e


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def logit_clip(p, eps=1e-6):
    p = np.clip(p, eps, 1-eps)
    return np.log(p) - np.log(1-p)

@torch.no_grad()
def collect_outputs(model, ds, idxs, batch_size=1024):
    dl = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idxs),
        batch_size=batch_size, shuffle=False
    )
    all_p, all_q, y_e, y_o, w = [], [], [], [], []
    for Xn, Xr, ye, yo, wt in dl:
        Xn = to_device(Xn); Xr = to_device(Xr)
        out = model(Xn, Xr)
        all_p.append(out['p'].detach().cpu().numpy())
        all_q.append(out['q'].detach().cpu().numpy())
        y_e.append(ye.numpy()); y_o.append(yo.numpy()); w.append(wt.numpy())
    P = np.concatenate(all_p); Q = np.concatenate(all_q)
    YE = np.concatenate(y_e); YO = np.concatenate(y_o); W = np.concatenate(w)
    mask_e = (YE==0) | (YE==1)
    mask_o = ((YO==0) | (YO==1))
    return P, Q, YE, YO, W, mask_e, mask_o


def fit_temperature_bin(probs, labels, weights=None, mask=None, max_iter=500, lr=0.05):
    if mask is None: mask = np.ones_like(labels, dtype=bool)
    m = mask & np.isfinite(probs) & (probs>0) & (probs<1)
    if weights is None: weights = np.ones_like(labels, dtype=np.float64)
    logit = logit_clip(probs[m])
    y = labels[m].astype(np.float64)
    w = weights[m].astype(np.float64)

    t_raw = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    opt = torch.optim.Adam([t_raw], lr=lr)
    for _ in range(max_iter):
        T = torch.nn.functional.softplus(t_raw) + 1e-6
        z = torch.from_numpy(logit) / T
        p_cal = torch.sigmoid(z)
        y_t = torch.from_numpy(y)
        w_t = torch.from_numpy(w)
        # weighted BCE
        loss = F.binary_cross_entropy(p_cal.float(), y_t.float(), weight=w_t.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    T = torch.nn.functional.softplus(t_raw).item()
    return max(1e-3, float(T))


def metrics_bin(probs, labels, thr, weights=None, mask=None):
    if mask is None:
        mask = np.ones_like(labels, dtype=bool)
    m = mask & np.isfinite(probs)

    if not np.any(m):
        return dict(acc=np.nan, prec=np.nan, rec=np.nan, f1=np.nan, tpr=np.nan, tnr=np.nan)

    y = labels[m].astype(int)
    p = probs[m]
    pred = (p >= thr).astype(int)
    w = np.ones_like(y, dtype=np.float64) if weights is None else np.asarray(weights[m], dtype=np.float64)

    tp = float(np.sum(((pred == 1) & (y == 1)).astype(np.float64) * w))
    tn = float(np.sum(((pred == 0) & (y == 0)).astype(np.float64) * w))
    fp = float(np.sum(((pred == 1) & (y == 0)).astype(np.float64) * w))
    fn = float(np.sum(((pred == 0) & (y == 1)).astype(np.float64) * w))

    denom = max(1e-9, tp + tn + fp + fn)
    acc = (tp + tn) / denom
    prec = tp / max(1e-9, tp + fp)
    rec  = tp / max(1e-9, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, (prec + rec))
    tpr = rec
    tnr = tn / max(1e-9, tn + fp)

    return dict(acc=acc, prec=prec, rec=rec, f1=f1, tpr=tpr, tnr=tnr)


def sweep_threshold(probs, labels, weights=None, mask=None,
                    metric='f1', min_recall=None, steps=71, lo=0.05, hi=0.95):
    best = None
    grid = np.linspace(lo, hi, steps)
    for thr in grid:
        m = metrics_bin(probs, labels, thr, weights=weights, mask=mask)
        if min_recall is not None and isfinite(m['rec']) and m['rec'] < min_recall:
            continue
        score = m[metric] if metric in m and isfinite(m[metric]) else -np.inf
        if (best is None) or (score > best['score']):
            best = dict(thr=float(thr), score=float(score), **m)
    return best


def build_concat_dataset(csv_dir):
    first = os.path.join(csv_dir, "episodes_1.csv")
    ds_first = LCEpisodeDataset(first, normalize=True)
    mu_std = (ds_first.mu, ds_first.std) if ds_first.mu is not None else None
    ds_list = [ds_first]
    for i in range(2,7):
        p = os.path.join(csv_dir, f"episodes_{i}.csv")
        if os.path.exists(p):
            ds_list.append(LCEpisodeDataset(p, normalize=True, stats=mu_std))
    return torch.utils.data.ConcatDataset(ds_list), mu_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_dir', type=str, default='dataN')
    ap.add_argument('--model_path', type=str, default='models/lc_game_NG.pth')
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--val_ratio', type=float, default=0.2)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--gate_scale', type=float, default=0.35)
    ap.add_argument('--qre_iters', type=int, default=40)
    ap.add_argument('--adv_clip', type=float, default=10.0)
    ap.add_argument('--v_lim', type=float, default=33.33)
    ap.add_argument('--horizon', type=float, default=6.0)
    ap.add_argument('--metric_e', type=str, default='f1', choices=['f1','acc','prec','rec','tpr','tnr'])
    ap.add_argument('--metric_o', type=str, default='f1', choices=['f1','acc','prec','rec','tpr','tnr'])
    ap.add_argument('--min_recall_o', type=float, default=None)
    ap.add_argument('--steps', type=int, default=71)
    ap.add_argument('--thr_lo', type=float, default=0.05)
    ap.add_argument('--thr_hi', type=float, default=0.95)
    ap.add_argument('--out_json', type=str, default='calib.json')
    args = ap.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed)

    ds_all, _ = build_concat_dataset(args.csv_dir)
    n = len(ds_all)
    idx_tr, idx_va = split_indices(n, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[INFO] dataset={n} | val={len(idx_va)}")

    model = LaneChangeGameDelta(
        enc_hidden=args.hidden,
        enc_layers=args.layers,
        enc_dropout=args.dropout,
        gate_scale=args.gate_scale,
        qre_iters=args.qre_iters,
        adv_clip=args.adv_clip,
        v_lim=args.v_lim,
        horizon=args.horizon
    )
    state = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(state, strict=False)
    model = to_device(model)
    model.eval()

    P, Q, YE, YO, W, mE, mO = collect_outputs(model, ds_all, idx_va)

    # 原始性能（默认阈值0.5）
    base_e = metrics_bin(P, YE, 0.5, weights=W, mask=mE)
    base_o = metrics_bin(Q, YO, 0.5, weights=W, mask=mO)
    print("\n== Baseline (thr=0.5) on VAL ==")
    print(f"EGO  : acc={base_e['acc']:.3f} f1={base_e['f1']:.3f} prec={base_e['prec']:.3f} rec={base_e['rec']:.3f}")
    print(f"OPP  : acc={base_o['acc']:.3f} f1={base_o['f1']:.3f} prec={base_o['prec']:.3f} rec={base_o['rec']:.3f}")

    # 温度校准
    T_p = fit_temperature_bin(P, YE, weights=W, mask=mE)
    T_q = fit_temperature_bin(Q, YO, weights=W, mask=mO)
    logit_p = logit_clip(P); logit_q = logit_clip(Q)
    P_cal = sigmoid(logit_p / T_p)
    Q_cal = sigmoid(logit_q / T_q)

    # 阈值扫
    best_e = sweep_threshold(P_cal, YE, weights=W, mask=mE,
                             metric=args.metric_e, steps=args.steps,
                             lo=args.thr_lo, hi=args.thr_hi)
    best_o = sweep_threshold(Q_cal, YO, weights=W, mask=mO,
                             metric=args.metric_o, steps=args.steps,
                             lo=args.thr_lo, hi=args.thr_hi,
                             min_recall=args.min_recall_o)

    print("\n== After Temperature + Threshold sweep (VAL) ==")
    print(f"T_p={T_p:.3f}, best thr_p={best_e['thr']:.3f} | {args.metric_e}={best_e['score']:.3f} "
          f"(acc={best_e['acc']:.3f}, prec={best_e['prec']:.3f}, rec={best_e['rec']:.3f})")
    print(f"T_q={T_q:.3f}, best thr_q={best_o['thr']:.3f} | {args.metric_o}={best_o['score']:.3f} "
          f"(acc={best_o['acc']:.3f}, prec={best_o['prec']:.3f}, rec={best_o['rec']:.3f})")

    out = {
        "T_p": T_p, "T_q": T_q,
        "thr_p": best_e['thr'], "thr_q": best_o['thr'],
        "metric_e": args.metric_e, "metric_o": args.metric_o,
        "val_ratio": args.val_ratio, "seed": args.seed
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[OK] saved calibration to {args.out_json}")


if __name__ == "__main__":
    main()
