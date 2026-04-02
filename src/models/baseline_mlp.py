import os, math, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam import SAM

# -----------------------
# utils
# -----------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def to_device(x):
    return x.cuda() if torch.cuda.is_available() else x

# -----------------------
# dataset (与原脚本一致)
# -----------------------

class LCEpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, normalize=True, stats=None):
        df = pd.read_csv(csv_path).reset_index(drop=True)
        self.df = df

        def geta(name, default=0.0):
            if name in df.columns:
                return df[name].values.astype('float32')
            return np.full(len(df), default, dtype='float32')

        lf_id = geta('leftFollowingId', 0.0)
        rf_id = geta('rightFollowingId', 0.0)
        hl_f = geta('has_left_following', 0.0)
        hr_f = geta('has_right_following', 0.0)
        lp_id = geta('leftPrecedingId', 0.0)
        rp_id = geta('rightPrecedingId', 0.0)
        hl_p = geta('has_left_preceding', 0.0)
        hr_p = geta('has_right_preceding', 0.0)
        left_sig = (lf_id > 0).astype('float32') + hl_f + (lp_id > 0).astype('float32') + hl_p
        right_sig = (rf_id > 0).astype('float32') + hr_f + (rp_id > 0).astype('float32') + hr_p
        is_left = left_sig >= right_sig
        if 'side' in df.columns:
            is_left = (df['side'].values == 'left')

        def pick(colL, colR, default=0.0):
            aL = geta(colL, default)
            aR = geta(colR, default)
            return np.where(is_left, aL, aR).astype('float32')

        v_e   = geta('xVelocity', 0.0)
        v_c   = geta('precedingXVelocity', 0.0)
        ttc_c = geta('ttc', 0.0)
        dhw_c = geta('dhw', 0.0)
        has_c = geta('has_c_preceding', 0.0)
        if 'has_c_preceding' not in df.columns:
            has_c = (geta('precedingId', 0.0) != 0).astype('float32')

        v_f   = pick('leftPreceding_V',   'rightPreceding_V',   0.0)
        ttc_f = pick('leftPreceding_TTC', 'rightPreceding_TTC', 0.0)
        dhw_f = pick('leftPreceding_DHW', 'rightPreceding_DHW', 0.0)

        v_r   = pick('leftFollowing_V',   'rightFollowing_V',   0.0)
        ttc_r = pick('leftFollowing_TTC', 'rightFollowing_TTC', 0.0)
        dhw_r = pick('leftFollowing_DHW', 'rightFollowing_DHW', 0.0)

        has_f = pick('has_left_preceding',  'has_right_preceding',  0.0)
        has_r = pick('has_left_following',  'has_right_following',  0.0)

        lane_w = geta('lane_width', 3.7)

        X_raw = np.stack([
            v_e, v_c, ttc_c, dhw_c,
            v_f, ttc_f, dhw_f,
            v_r, ttc_r, dhw_r,
            has_c, has_f, has_r, lane_w
        ], axis=1).astype('float32')

        self.mu = None
        self.std = None
        X = X_raw.copy()
        if normalize:
            if stats is None:
                self.mu = X.mean(0).astype('float32')
                self.std = (X.std(0) + 1e-6).astype('float32')
            else:
                self.mu, self.std = stats
            X = (X - self.mu) / self.std

        self.X = torch.from_numpy(X)
        self.X_raw = torch.from_numpy(X_raw)
        self.y_e = torch.from_numpy(geta('y_e', 0.0))
        self.y_o = torch.from_numpy(geta('y_o', -1.0))
        self.weight = torch.from_numpy(geta('sample_weight', 1.0))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.X[i], self.X_raw[i], self.y_e[i], self.y_o[i], self.weight[i]

# -----------------------
# MLP baseline 模型
# -----------------------

class MLPEncoder(nn.Module):
    def __init__(self, in_dim, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        blocks = []
        d = in_dim
        for _ in range(layers):
            blocks.append(nn.Linear(d, hidden))
            blocks.append(nn.SiLU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            d = hidden
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)

class LaneChangeMLP(nn.Module):
    def __init__(self, in_dim=14, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        self.encoder = MLPEncoder(in_dim=in_dim, hidden=hidden, layers=layers, dropout=dropout)
        self.head_e = nn.Linear(hidden, 1)  # ego LC
        self.head_o = nn.Linear(hidden, 1)  # opponent yield

    def forward(self, Xn, Xr=None):
        h = self.encoder(Xn)
        p = torch.sigmoid(self.head_e(h)).squeeze(-1)
        q = torch.sigmoid(self.head_o(h)).squeeze(-1)
        return {"p": p, "q": q}

# -----------------------
# loss & metric helpers
# -----------------------

def binary_valid_mask(y):
    return ((y == 0) | (y == 1)) & (~torch.isnan(y))

def bce_with_mask(pred, target, mask, pos_weight=None, weight=None, label_smoothing=0.0):
    pred = pred[mask].clamp(1e-6, 1 - 1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return torch.tensor(0., device=pred.device, requires_grad=True)

    if label_smoothing > 0.0:
        target = target * (1.0 - label_smoothing) + 0.5 * label_smoothing

    if weight is None:
        w_eff = torch.ones_like(pred)
    else:
        w_eff = weight[mask].float()

    if pos_weight is not None:
        if not torch.is_tensor(pos_weight):
            pos_weight = torch.tensor(pos_weight, device=pred.device, dtype=pred.dtype)
        cls_w = (1.0 - target) + pos_weight * target
        w_eff = w_eff * cls_w

    loss = F.binary_cross_entropy(pred, target, weight=w_eff, reduction='mean')
    return loss

def compute_pos_weight(y):
    pos = (y == 1).sum().item()
    neg = (y == 0).sum().item()
    if pos == 0:
        return None
    return torch.tensor(neg / max(1, pos), dtype=torch.float32, device=y.device)

def bce_asym_with_mask(pred, target, mask, w_neg=1.0, w_pos=1.0, weight=None, label_smoothing=0.0):
    pred = pred[mask].clamp(1e-6, 1 - 1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return torch.tensor(0., device=pred.device, requires_grad=True)

    if label_smoothing > 0.0:
        target = target * (1.0 - label_smoothing) + 0.5 * label_smoothing

    w_neg = torch.as_tensor(w_neg, device=pred.device, dtype=pred.dtype)
    w_pos = torch.as_tensor(w_pos, device=pred.device, dtype=pred.dtype)
    cls_w = torch.where(target > 0.5, w_pos, w_neg)

    if weight is not None:
        cls_w = cls_w * weight[mask].float()

    loss = F.binary_cross_entropy(pred, target, weight=cls_w, reduction='mean')
    return loss

def asymmetric_focal_with_mask(pred, target, mask, gamma_pos=0.0, gamma_neg=2.0, weight=None, eps=1e-8):
    p = pred[mask].clamp(1e-6, 1 - 1e-6)
    y = target[mask].float()
    if p.numel() == 0:
        return torch.tensor(0., device=p.device, requires_grad=True)

    loss_pos = - y * ((1 - p) ** gamma_pos) * torch.log(p + eps)
    loss_neg = - (1 - y) * (p ** gamma_neg) * torch.log(1 - p + eps)
    loss = loss_pos + loss_neg
    if weight is not None:
        loss = loss * weight[mask].float()
    return loss.mean()

# -----------------------
# train / eval loops
# -----------------------

def train_loop(model, ds_train, ds_val,
               epochs=10,
               lr=1e-3, min_lr=1e-5, warmup_frac=0.1, wd=5e-4,
               alpha_o=0.5,
               label_smoothing=0.0, grad_clip=5.0,
               batch_size=256, val_batch_size=512,
               loss_o_type='asym_bce', w_neg_o=3.0, w_pos_o=1.0,
               gamma_pos_o=0.0, gamma_neg_o=2.0):

    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    dl_val   = torch.utils.data.DataLoader(ds_val,   batch_size=val_batch_size, shuffle=False)

    model = to_device(model)

    base_opt = torch.optim.AdamW
    opt = SAM(
        model.parameters(),
        base_optimizer=base_opt,
        lr=lr,
        weight_decay=wd,
        rho=0.05,
        adaptive=False
    )

    def lr_lambda(step, total_steps):
        wf = int(total_steps * warmup_frac)
        if step < wf:
            return (step + 1) / max(1, wf)
        t = (step - wf) / max(1, (total_steps - wf))
        return min_lr / lr + (1 - min_lr / lr) * 0.5 * (1 + math.cos(math.pi * t))

    total_steps = epochs * len(dl_train) if len(dl_train) > 0 else 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt.base_optimizer,
        lr_lambda=lambda s: lr_lambda(s, total_steps)
    )

    best_e = float('inf')
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_batches = 0

        for step_in_ep, (Xn, Xr, y_e, y_o, w) in enumerate(dl_train):
            Xn, y_e, y_o, w = to_device(Xn), to_device(y_e), to_device(y_o), to_device(w)

            out = model(Xn)
            p, q = out['p'], out['q']

            mask_e = binary_valid_mask(y_e)
            mask_o = binary_valid_mask(y_o)
            pw_e = compute_pos_weight(y_e)

            loss_e = bce_with_mask(
                p, y_e, mask_e,
                pos_weight=pw_e, weight=w,
                label_smoothing=label_smoothing
            )

            if loss_o_type == 'asym_bce':
                loss_o = bce_asym_with_mask(
                    q, y_o, mask_o,
                    w_neg=w_neg_o, w_pos=w_pos_o,
                    weight=w, label_smoothing=label_smoothing
                )
            elif loss_o_type == 'afl':
                loss_o = asymmetric_focal_with_mask(
                    q, y_o, mask_o,
                    gamma_pos=gamma_pos_o, gamma_neg=gamma_neg_o,
                    weight=w
                )
            else:
                pw_o = compute_pos_weight(y_o[mask_o]) if mask_o.any() else None
                loss_o = bce_with_mask(q, y_o, mask_o, pos_weight=pw_o, weight=w, label_smoothing=label_smoothing)

            loss = loss_e + alpha_o * loss_o
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.first_step(zero_grad=True)

            # second forward / SAM step
            out2 = model(Xn)
            p2, q2 = out2['p'], out2['q']

            loss_e2 = bce_with_mask(
                p2, y_e, mask_e,
                pos_weight=pw_e, weight=w,
                label_smoothing=label_smoothing
            )

            if loss_o_type == 'asym_bce':
                loss_o2 = bce_asym_with_mask(
                    q2, y_o, mask_o,
                    w_neg=w_neg_o, w_pos=w_pos_o,
                    weight=w, label_smoothing=label_smoothing
                )
            elif loss_o_type == 'afl':
                loss_o2 = asymmetric_focal_with_mask(
                    q2, y_o, mask_o,
                    gamma_pos=gamma_pos_o, gamma_neg=gamma_neg_o,
                    weight=w
                )
            else:
                pw_o2 = compute_pos_weight(y_o[mask_o]) if mask_o.any() else None
                loss_o2 = bce_with_mask(q2, y_o, mask_o, pos_weight=pw_o2, weight=w, label_smoothing=label_smoothing)

            loss2 = loss_e2 + alpha_o * loss_o2
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.second_step(zero_grad=True)

            scheduler.step()
            tr_loss += loss.item()
            n_batches += 1

        val_metrics = eval_loop(model, dl_val)
        print(f"Epoch {ep:02d} | train_loss={tr_loss/max(1,n_batches):.4f} | "
              f"val_e_BCE={val_metrics['bce_e']:.4f} acc_e={val_metrics['acc_e']:.3f} | "
              f"val_o_BCE={val_metrics['bce_o']:.4f} acc_o={val_metrics['acc_o']:.3f} | "
              f"avg_p={val_metrics['avg_p']:.3f} avg_q={val_metrics['avg_q']:.3f}")

        if val_metrics['bce_e'] < best_e:
            best_e = val_metrics['bce_e']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(next(model.parameters()).device) for k, v in best_state.items()})

def eval_loop(model, dl):
    model.eval()
    tot_e, tot_o, cnt_e, cnt_o = 0.0, 0.0, 0, 0
    correct_e, correct_o, n_e, n_o = 0, 0, 0, 0
    p_list, q_list = [], []

    with torch.no_grad():
        for Xn, Xr, y_e, y_o, w in dl:
            Xn, y_e, y_o, w = to_device(Xn), to_device(y_e), to_device(y_o), to_device(w)
            out = model(Xn)
            p, q = out['p'], out['q']
            p_list.append(p)
            q_list.append(q)

            mask_e = binary_valid_mask(y_e)
            mask_o = binary_valid_mask(y_o)
            pw_e = compute_pos_weight(y_e)
            pw_o = compute_pos_weight(y_o[mask_o]) if mask_o.any() else None
            if pw_o is not None:
                pw_o = torch.clamp(pw_o, max=torch.tensor(6.0, device=pw_o.device))

            le = bce_with_mask(p, y_e, mask_e, pos_weight=pw_e, weight=w)
            lo = bce_with_mask(q, y_o, mask_o, pos_weight=pw_o, weight=w)

            tot_e += le.item()
            cnt_e += 1
            tot_o += lo.item()
            cnt_o += 1

            pred_e = (p >= 0.5).float()
            correct_e += ((pred_e[mask_e] == y_e[mask_e]).float()).sum().item()
            n_e += mask_e.sum().item()

            if mask_o.any():
                pred_o = (q >= 0.5).float()
                correct_o += ((pred_o[mask_o] == y_o[mask_o]).float()).sum().item()
                n_o += mask_o.sum().item()

    return {
        'bce_e': tot_e / max(1, cnt_e),
        'bce_o': tot_o / max(1, cnt_o),
        'acc_e': correct_e / max(1, n_e),
        'acc_o': correct_o / max(1, n_o),
        'avg_p': torch.cat(p_list).mean().item(),
        'avg_q': torch.cat(q_list).mean().item(),
    }

# -----------------------
# main
# -----------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='dataN/episodes_1.csv')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--val_batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--min_lr', type=float, default=3e-5)
    parser.add_argument('--warmup_frac', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha_o', type=float, default=0.5)
    parser.add_argument('--label_smooth', type=float, default=0.05)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--loss_o_type', type=str, default='asym_bce', choices=['bce', 'asym_bce', 'afl'])
    parser.add_argument('--w_neg_o', type=float, default=3.0)
    parser.add_argument('--w_pos_o', type=float, default=1.0)
    parser.add_argument('--gamma_pos_o', type=float, default=0.0)
    parser.add_argument('--gamma_neg_o', type=float, default=2.0)
    args = parser.parse_args()

    set_seed(args.seed)

    base_dir = os.path.dirname(args.csv) if os.path.dirname(args.csv) != '' else '.'

    ds_list = []
    mu_std = None

    for i in range(1, 7):
        csv_i = os.path.join(base_dir, f"episodes_{i}.csv")
        if not os.path.exists(csv_i):
            print(f"[skip] {csv_i} not found")
            continue

        ds_i = LCEpisodeDataset(csv_i, normalize=True, stats=mu_std)
        if mu_std is None:
            mu_std = (ds_i.mu, ds_i.std) if ds_i.mu is not None else None

        ds_list.append(ds_i)
        print(csv_i)

    ds_all = torch.utils.data.ConcatDataset(ds_list)

    idx_tr = np.arange(len(ds_all))
    np.random.RandomState(args.seed).shuffle(idx_tr)
    k = int(len(ds_all) * (1 - args.val_ratio))
    idx_tr_split, idx_va_split = idx_tr[:k], idx_tr[k:]

    subset_tr = torch.utils.data.Subset(ds_all, idx_tr_split)
    subset_va = torch.utils.data.Subset(ds_all, idx_va_split)

    print("Num samples:", len(ds_all), "| Train:", len(subset_tr), "Val:", len(subset_va))

    model = LaneChangeMLP(
        in_dim=14,
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout
    )
    model = to_device(model)

    train_loop(
        model,
        subset_tr,
        subset_va,
        epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_frac=args.warmup_frac,
        wd=args.weight_decay,
        alpha_o=args.alpha_o,
        label_smoothing=args.label_smooth,
        grad_clip=args.grad_clip,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        loss_o_type=args.loss_o_type,
        w_neg_o=args.w_neg_o,
        w_pos_o=args.w_pos_o,
        gamma_pos_o=args.gamma_pos_o,
        gamma_neg_o=args.gamma_neg_o
    )

    os.makedirs("models", exist_ok=True)
    save_path = "models/lc_mlp_NG.pth"
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] MLP model saved to {save_path}")

if __name__ == "__main__":
    main()
