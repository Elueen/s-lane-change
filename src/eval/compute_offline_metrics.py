import argparse
import numpy as np
import pandas as pd
import os

def binary_stats(y_true, y_pred):
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = np.logical_and(y_true == 1, y_pred == 1).sum()
    tn = np.logical_and(y_true == 0, y_pred == 0).sum()
    fp = np.logical_and(y_true == 0, y_pred == 1).sum()
    fn = np.logical_and(y_true == 1, y_pred == 0).sum()
    n = tp + tn + fp + fn
    eps = 1e-8
    acc = (tp + tn) / max(1, n)
    prec1 = tp / max(1, tp + fp + eps)
    rec1 = tp / max(1, tp + fn + eps)
    f1_1 = 2 * prec1 * rec1 / max(prec1 + rec1 + eps, eps)
    prec0 = tn / max(1, tn + fn + eps)
    rec0 = tn / max(1, tn + fp + eps)
    f1_0 = 2 * prec0 * rec0 / max(prec0 + rec0 + eps, eps)
    macro_f1 = 0.5 * (f1_0 + f1_1)
    bal_acc = 0.5 * (rec0 + rec1)
    return acc, prec1, rec1, f1_1, macro_f1, bal_acc

def pr_auc_score(y_true, y_score):
    y_true = y_true.astype(float)
    y_score = y_score.astype(float)
    order = np.argsort(-y_score)
    y_true = y_true[order]
    y_score = y_score[order]
    tp = np.cumsum(y_true)
    fp = np.cumsum(1.0 - y_true)
    denom = tp + fp
    denom[denom == 0] = 1.0
    precision = tp / denom
    if tp[-1] == 0:
        return 0.0
    recall = tp / tp[-1]
    auc = np.trapz(precision, recall)
    return float(auc)

def cross_entropy(y_true, p):
    eps = 1e-8
    y = y_true.astype(float)
    p = np.clip(p.astype(float), eps, 1.0 - eps)
    ce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(ce)

def brier_score(y_true, p):
    y = y_true.astype(float)
    p = p.astype(float)
    return float(np.mean((p - y) ** 2))

def ece_score(y_true, p, n_bins=10):
    y = y_true.astype(float)
    p = p.astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.digitize(p, bins) - 1
    indices[indices < 0] = 0
    indices[indices >= n_bins] = n_bins - 1
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        mask = indices == b
        m = mask.sum()
        if m == 0:
            continue
        avg_p = p[mask].mean()
        avg_y = y[mask].mean()
        ece += (m / n) * abs(avg_p - avg_y)
    return float(ece)

def pearson_corr(x, y):
    x = x.astype(float)
    y = y.astype(float)
    if x.size < 2:
        return 0.0
    xm = x.mean()
    ym = y.mean()
    xs = x - xm
    ys = y - ym
    denom = np.sqrt((xs ** 2).sum() * (ys ** 2).sum())
    if denom == 0.0:
        return 0.0
    return float((xs * ys).sum() / denom)

def pcsr(delta_u, prob, eps=1e-4):
    du = delta_u.astype(float)
    p = prob.astype(float)
    valid = np.abs(du) > eps
    if valid.sum() == 0:
        return 0.0
    du = du[valid]
    p = p[valid]
    sign = np.sign(du)
    decision = (p > 0.5).astype(int)
    consistent_pos = np.logical_and(sign > 0, decision == 1)
    consistent_neg = np.logical_and(sign < 0, decision == 0)
    consistent = np.logical_or(consistent_pos, consistent_neg)
    return float(consistent.mean())

def esi_scores(df, n_bins=5):
    v = df["v_e"].to_numpy()
    ttc_r = df["ttc_r"].to_numpy()
    dhw_r = df["dhw_r"].to_numpy()
    p = df["p"].to_numpy()
    q = df["q"].to_numpy()
    def digitize_feature(x):
        x = x.astype(float)
        finite = np.isfinite(x)
        if finite.sum() == 0:
            return np.zeros_like(x, dtype=int)
        x_valid = x[finite]
        if np.all(x_valid == x_valid[0]):
            bins = np.linspace(x_valid[0] - 1.0, x_valid[0] + 1.0, n_bins + 1)
        else:
            bins = np.linspace(x_valid.min(), x_valid.max(), n_bins + 1)
        idx = np.zeros_like(x, dtype=int)
        idx_valid = np.digitize(x_valid, bins) - 1
        idx_valid[idx_valid < 0] = 0
        idx_valid[idx_valid >= n_bins] = n_bins - 1
        idx[finite] = idx_valid
        return idx
    bi_v = digitize_feature(v)
    bi_t = digitize_feature(ttc_r)
    bi_d = digitize_feature(dhw_r)
    context_id = bi_v * n_bins * n_bins + bi_t * n_bins + bi_d
    uniq = np.unique(context_id)
    var_p_list = []
    var_q_list = []
    for cid in uniq:
        mask = context_id == cid
        if mask.sum() < 2:
            continue
        var_p_list.append(p[mask].var())
        var_q_list.append(q[mask].var())
    esi_p = float(np.mean(var_p_list)) if len(var_p_list) > 0 else 0.0
    esi_q = float(np.mean(var_q_list)) if len(var_q_list) > 0 else 0.0
    return esi_p, esi_q

def risk_subset_mask(df, ttc_thr):
    ttc_c = df["ttc_c"].to_numpy().astype(float)
    ttc_r = df["ttc_r"].to_numpy().astype(float)
    mask = np.logical_or(ttc_c < ttc_thr, ttc_r < ttc_thr)
    return mask

parser = argparse.ArgumentParser()
parser.add_argument("--pred_files", nargs="+", required=True)
parser.add_argument("--names", nargs="*")
parser.add_argument("--p_thresh", type=float, default=0.5)
parser.add_argument("--ttc_thr", type=float, default=3.0)
parser.add_argument("--n_bins_context", type=int, default=5)
parser.add_argument("--out", type=str, default="")
args = parser.parse_args()

files = args.pred_files
names = args.names if args.names is not None and len(args.names) == len(files) else None
rows = []
for i, f in enumerate(files):
    df = pd.read_csv(f)
    name = names[i] if names is not None else os.path.splitext(os.path.basename(f))[0]
    mask_valid = np.logical_or(df["y_e"].to_numpy() == 0, df["y_e"].to_numpy() == 1)
    dfv = df[mask_valid]
    if len(dfv) == 0:
        continue
    y = dfv["y_e"].to_numpy().astype(int)
    p = dfv["p"].to_numpy().astype(float)
    y_hat = (p >= args.p_thresh).astype(int)
    acc, prec1, rec1, f1_1, macro_f1, bal_acc = binary_stats(y, y_hat)
    pr_auc = pr_auc_score(y, p)
    ce = cross_entropy(y, p)
    bs = brier_score(y, p)
    ece = ece_score(y, p, n_bins=10)
    risk_mask = risk_subset_mask(dfv, args.ttc_thr)
    y_r = y[risk_mask]
    p_r = p[risk_mask]
    if y_r.size > 0:
        y_hat_r = (p_r >= args.p_thresh).astype(int)
        _, _, rec1_r, f1_1_r, _, _ = binary_stats(y_r, y_hat_r)
    else:
        rec1_r = 0.0
        f1_1_r = 0.0
    unsafe_mask = np.logical_and(risk_mask, y == 0)
    if unsafe_mask.sum() > 0:
        unsafe_fp_rate = float((p[unsafe_mask] >= args.p_thresh).mean())
    else:
        unsafe_fp_rate = 0.0
    has_du = "dUe" in dfv.columns and "dUo" in dfv.columns
    if has_du:
        dUe = dfv["dUe"].to_numpy().astype(float)
        dUo = dfv["dUo"].to_numpy().astype(float)
        pcsr_e = pcsr(dUe, p)
        pcsr_o = pcsr(dUo, dfv["q"].to_numpy().astype(float))
        corr_e = pearson_corr(dUe, p)
        corr_o = pearson_corr(dUo, dfv["q"].to_numpy().astype(float))
    else:
        pcsr_e = 0.0
        pcsr_o = 0.0
        corr_e = 0.0
        corr_o = 0.0
    has_context = all(col in dfv.columns for col in ["v_e", "ttc_r", "dhw_r"])
    if has_context:
        esi_p, esi_q = esi_scores(dfv, n_bins=args.n_bins_context)
    else:
        esi_p, esi_q = 0.0, 0.0
    row = {
        "model": name,
        "acc": acc,
        "precision": prec1,
        "recall": rec1,
        "f1": f1_1,
        "macro_f1": macro_f1,
        "balanced_acc": bal_acc,
        "pr_auc": pr_auc,
        "ce": ce,
        "brier": bs,
        "ece": ece,
        "recall_high_risk": rec1_r,
        "f1_high_risk": f1_1_r,
        "unsafe_fp_rate": unsafe_fp_rate,
        "pcsr_e": pcsr_e,
        "pcsr_o": pcsr_o,
        "corr_dUe_p": corr_e,
        "corr_dUo_q": corr_o,
        "esi_p": esi_p,
        "esi_q": esi_q,
    }
    rows.append(row)

if len(rows) == 0:
    print("no valid predictions")
else:
    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) != "" else ".", exist_ok=True)
        res_df.to_csv(args.out, index=False)
