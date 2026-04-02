import os, math, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam import SAM


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(x):
    return x.cuda() if torch.cuda.is_available() else x


def sp_inv(val: float) -> torch.Tensor:
    """Inverse of softplus for a positive scalar initial value."""
    return torch.log(torch.expm1(torch.tensor(val)))


class LCEpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path: str, normalize: bool = True, stats=None):
        df = pd.read_csv(csv_path).reset_index(drop=True)
        self.df = df

        def geta(name, default=0.0):
            if name in df.columns:
                return df[name].values.astype('float32')
            return np.full(len(df), default, dtype='float32')

        # decide target side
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

        v_e = geta('xVelocity', 0.0)
        v_c = geta('precedingXVelocity', 0.0)
        ttc_c = geta('ttc', 0.0)
        dhw_c = geta('dhw', 0.0)
        has_c = geta('has_c_preceding', 0.0)
        if 'has_c_preceding' not in df.columns:
            has_c = (geta('precedingId', 0.0) != 0).astype('float32')

        v_f = pick('leftPreceding_V', 'rightPreceding_V', 0.0)
        ttc_f = pick('leftPreceding_TTC', 'rightPreceding_TTC', 0.0)
        dhw_f = pick('leftPreceding_DHW', 'rightPreceding_DHW', 0.0)

        v_r = pick('leftFollowing_V', 'rightFollowing_V', 0.0)
        ttc_r = pick('leftFollowing_TTC', 'rightFollowing_TTC', 0.0)
        dhw_r = pick('leftFollowing_DHW', 'rightFollowing_DHW', 0.0)

        has_f = pick('has_left_preceding', 'has_right_preceding', 0.0)
        has_r = pick('has_left_following', 'has_right_following', 0.0)
        lane_w = geta('lane_width', 3.7)

        X_raw = np.stack(
            [
                v_e, v_c, ttc_c, dhw_c,
                v_f, ttc_f, dhw_f,
                v_r, ttc_r, dhw_r,
                has_c, has_f, has_r, lane_w,
            ],
            axis=1,
        ).astype('float32')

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
        return (
            self.X[i],
            self.X_raw[i],
            self.y_e[i],
            self.y_o[i],
            self.weight[i],
        )


class SafetyMaps(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(2.0)))
        self.log_ds = nn.Parameter(torch.tensor(math.log(5.0)))
        self.k_ttc = nn.Parameter(torch.tensor(2.0))
        self.k_dhw = nn.Parameter(torch.tensor(0.8))

    def phi(self, ttc):
        tau = torch.exp(self.log_tau)
        k = F.softplus(self.k_ttc)
        return torch.sigmoid(k * (ttc - tau))

    def psi(self, dhw):
        ds = torch.exp(self.log_ds)
        k = F.softplus(self.k_dhw)
        return torch.sigmoid(k * (dhw - ds))


class PayoffBuilderDelta(nn.Module):
    def __init__(self, gate_scale=0.25, v_lim=None, horizon=6.0, use_gating: bool = True):
        super().__init__()
        self.sm = SafetyMaps()
        self.w_e_logits = nn.Parameter(
            torch.stack(
                [sp_inv(0.8), sp_inv(1.5), sp_inv(0.2), sp_inv(0.3)]
            )
        )
        self.w_o_logits = nn.Parameter(
            torch.stack(
                [sp_inv(0.8), sp_inv(0.6), sp_inv(0.2), sp_inv(1.0)]
            )
        )
        self.alpha_sr = nn.Parameter(torch.tensor(0.5))
        self.delta_s = nn.Parameter(torch.tensor(0.2))
        self.c_rec = nn.Parameter(torch.tensor(1.0))
        self.c_opp = nn.Parameter(torch.tensor(1.0))
        self.kappa_lat = nn.Parameter(torch.tensor(1.0))
        self.wC_lat = nn.Parameter(sp_inv(0.05))
        self.wC_lon = nn.Parameter(sp_inv(0.10))
        self.a_t = nn.Parameter(torch.tensor(0.02))
        self.b_t = nn.Parameter(torch.tensor(1.5))
        self.v_lim = None if v_lim is None or v_lim <= 0 else float(v_lim)
        self.T_max = horizon
        self.gate_scale = gate_scale
        self.use_gating = use_gating

    def forward(self, X_raw, gates=None):
        v_e, v_c, ttc_c, dhw_c, v_f, ttc_f, dhw_f, v_r, ttc_r, dhw_r, has_c, has_f, has_r, lane_w = X_raw.unbind(
            dim=1
        )

        def apply_has(x, h):
            return h * x + (1.0 - h)

        phi_f = apply_has(self.sm.phi(ttc_f), has_f)
        psi_f = apply_has(self.sm.psi(dhw_f), has_f)
        phi_r = apply_has(self.sm.phi(ttc_r), has_r)
        psi_r = apply_has(self.sm.psi(dhw_r), has_r)
        phi_c = apply_has(self.sm.phi(ttc_c), has_c)
        psi_c = apply_has(self.sm.psi(dhw_c), has_c)

        # base weights (global, positive)
        w_e = F.softplus(self.w_e_logits)
        w_o = F.softplus(self.w_o_logits)

        if gates is not None and self.use_gating:
            # gates shape: [B, 8] -> first 4 for ego, last 4 for opponent
            g = 1.0 + self.gate_scale * torch.tanh(gates)
            g_e = g[:, :4]
            g_o = g[:, 4:8]
            w_e = w_e.unsqueeze(0) * g_e
            w_o = w_o.unsqueeze(0) * g_o
        else:
            # broadcast global weights to batch
            w_e = w_e.unsqueeze(0).expand(X_raw.size(0), -1)
            w_o = w_o.unsqueeze(0).expand(X_raw.size(0), -1)

        wSe = w_e[:, 0]
        wEe = w_e[:, 1]
        wCe = w_e[:, 2]
        wRe = w_e[:, 3]

        wSo = w_o[:, 0]
        wEo = w_o[:, 1]
        wCo = w_o[:, 2]
        wRo = w_o[:, 3]

        # future speeds (current vs target lane)
        vlim = torch.full_like(v_e, float("inf")) if self.v_lim is None else torch.full_like(
            v_e, self.v_lim
        )
        v_future_cur = torch.where(has_c > 0.5, torch.minimum(vlim, v_c), vlim)
        v_future_tar = torch.where(has_f > 0.5, torch.minimum(vlim, v_f), vlim)

        # ego safety / efficiency / comfort / risk
        S_e_C = self.alpha_sr * (phi_f + psi_f) + (1.0 - self.alpha_sr) * (phi_r + psi_r)
        S_e_K = (phi_c + psi_c)
        dS_e = S_e_C - S_e_K

        dE_e = v_future_tar - v_future_cur

        T_lc = torch.clamp(self.a_t * v_e + self.b_t, 1.0, self.T_max)
        a_y = self.kappa_lat * lane_w / (T_lc ** 2 + 1e-6)
        a_x_C = (v_future_tar - v_e) / (T_lc + 1e-6)
        a_x_S = (v_future_cur - v_e) / (T_lc + 1e-6)
        C_e_C = F.softplus(self.wC_lat) * (a_y ** 2) + F.softplus(self.wC_lon) * (a_x_C ** 2)
        C_e_S = F.softplus(self.wC_lon) * (a_x_S ** 2)
        dC_e = -(C_e_C - C_e_S)

        succ_Y = 0.5 * (phi_r + psi_r)
        succ_N = 0.8 * succ_Y
        risk_C_Y = (1.0 - succ_Y) * F.softplus(self.c_rec)
        risk_C_N = (1.0 - succ_N) * F.softplus(self.c_rec)

        Ue_S_N = torch.zeros_like(dS_e)
        Ue_S_Y = torch.zeros_like(dS_e)
        Ue_C_Y = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_Y
        Ue_C_N = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_N

        # opponent utilities
        S_o_Y = (phi_r + psi_r)
        S_o_N = S_o_Y - F.softplus(self.delta_s)

        v_opp = v_r
        v_opp_new_Y = torch.minimum(v_opp, v_e)
        v_opp_new_N = v_opp

        dE_opp_Y = v_opp_new_Y - v_opp_new_N

        risk_o_CN = (1.0 - succ_N) * F.softplus(self.c_opp)
        risk_o_CY = (1.0 - succ_Y) * F.softplus(self.c_opp)

        a_x_opp_Y = (v_opp_new_Y - v_opp) / (T_lc + 1e-6)
        a_x_opp_N = (v_opp_new_N - v_opp) / (T_lc + 1e-6)

        C_o_Y = F.softplus(self.wC_lon) * (a_x_opp_Y ** 2)
        C_o_N = F.softplus(self.wC_lon) * (a_x_opp_N ** 2)

        B00 = torch.zeros_like(dS_e)
        B01 = torch.zeros_like(dS_e)
        B10 = wSo * S_o_N - wRo * risk_o_CN - wCo * C_o_N
        B11 = wSo * S_o_Y + wEo * dE_opp_Y - wRo * risk_o_CY - wCo * C_o_Y

        A = torch.stack(
            [
                torch.stack([Ue_S_N, Ue_S_Y], dim=-1),
                torch.stack([Ue_C_N, Ue_C_Y], dim=-1),
            ],
            dim=1,
        )
        B = torch.stack(
            [
                torch.stack([B00, B01], dim=-1),
                torch.stack([B10, B11], dim=-1),
            ],
            dim=1,
        )
        return A, B


class MLPEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        blocks = []
        d = in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.SiLU()]
            if dropout > 0:
                blocks += [nn.Dropout(dropout)]
            d = hidden
        blocks += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


class QRELayer(nn.Module):
    def __init__(self, iters=40, adv_clip=5.0):
        super().__init__()
        self.iters = iters
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0)))
        self.adv_clip = adv_clip

    def forward(self, A, B):
        lam = F.softplus(self.log_temp) + 1e-6
        Bsz = A.shape[0]
        p = A.new_full((Bsz,), 0.5)
        q = A.new_full((Bsz,), 0.5)
        for _ in range(self.iters):
            Ue_C = q * A[:, 1, 1] + (1 - q) * A[:, 1, 0]
            Ue_S = q * A[:, 0, 1] + (1 - q) * A[:, 0, 0]
            adv_e = torch.clamp(Ue_C - Ue_S, -self.adv_clip, self.adv_clip)
            p = torch.sigmoid(lam * adv_e)

            Uo_Y = p * B[:, 1, 1] + (1 - p) * B[:, 0, 1]
            Uo_N = p * B[:, 1, 0] + (1 - p) * B[:, 0, 0]
            adv_o = torch.clamp(Uo_Y - Uo_N, -self.adv_clip, self.adv_clip)
            q = torch.sigmoid(lam * adv_o)

        joint = torch.stack(
            [(1 - p) * (1 - q), (1 - p) * q, p * (1 - q), p * q],
            dim=-1,
        )
        return p, q, joint


class LaneChangeGameDelta(nn.Module):
    def __init__(
        self,
        enc_hidden=64,
        enc_layers=2,
        enc_dropout=0.0,
        gate_scale=0.25,
        qre_iters=40,
        adv_clip=5.0,
        v_lim=None,
        horizon=6.0,
        use_gating: bool = True,
    ):
        super().__init__()
        self.use_gating = use_gating
        self.encoder = MLPEncoder(
            in_dim=14,
            out_dim=8,
            hidden=enc_hidden,
            layers=enc_layers,
            dropout=enc_dropout,
        )
        self.payoff = PayoffBuilderDelta(
            gate_scale=gate_scale,
            v_lim=v_lim,
            horizon=horizon,
            use_gating=use_gating,
        )
        self.qre = QRELayer(iters=qre_iters, adv_clip=adv_clip)

    def forward(self, X_norm, X_raw):
        gates = self.encoder(X_norm) if self.use_gating else None
        A, B = self.payoff(X_raw, gates=gates)
        p, q, joint = self.qre(A, B)
        return {"p": p, "q": q, "joint": joint, "A": A, "B": B}


def split_indices(n, val_ratio=0.2, seed=42):
    idx = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    k = int(n * (1 - val_ratio))
    return idx[:k], idx[k:]


def inv_softplus(y, eps=1e-6):
    y = torch.clamp(y, min=eps)
    return torch.log(torch.expm1(y))


def binary_valid_mask(y):
    return ((y == 0) | (y == 1)) & (~torch.isnan(y))


def bce_with_mask(pred, target, mask, pos_weight=None, weight=None, label_smoothing=0.0):
    pred = pred[mask].clamp(1e-6, 1 - 1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return torch.tensor(0.0, device=target.device, requires_grad=True)
    if label_smoothing > 0.0:
        target = target * (1.0 - label_smoothing) + 0.5 * label_smoothing
    if weight is None:
        w = torch.ones_like(pred)
    else:
        w = weight[mask].float()
    if pos_weight is not None:
        if not torch.is_tensor(pos_weight):
            pos_weight = torch.tensor(pos_weight, device=pred.device, dtype=pred.dtype)
        eff_w = (1.0 - target) + pos_weight * target
        w = w * eff_w
    loss = F.binary_cross_entropy(pred, target, weight=w, reduction="mean")
    return loss


def compute_pos_weight(y, mask=None):
    if mask is not None:
        y = y[mask]
    pos = (y == 1).sum().item()
    neg = (y == 0).sum().item()
    if pos == 0:
        return None
    return float(neg / max(1, pos))


def bce_asym_with_mask(pred, target, mask, w_neg=1.0, w_pos=1.0, weight=None, label_smoothing=0.0):
    pred = pred[mask].clamp(1e-6, 1 - 1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    if label_smoothing > 0.0:
        target = target * (1.0 - label_smoothing) + 0.5 * label_smoothing
    w_neg_t = torch.as_tensor(w_neg, device=pred.device, dtype=pred.dtype)
    w_pos_t = torch.as_tensor(w_pos, device=pred.device, dtype=pred.dtype)
    cls_w = torch.where(target > 0.5, w_pos_t, w_neg_t)
    if weight is not None:
        cls_w = cls_w * weight[mask].float()
    loss = F.binary_cross_entropy(pred, target, weight=cls_w, reduction="mean")
    return loss


def asymmetric_focal_with_mask(pred, target, mask, gamma_pos=0.0, gamma_neg=2.0, weight=None, eps=1e-8):
    p = pred[mask].clamp(1e-6, 1 - 1e-6)
    y = target[mask].float()
    if p.numel() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    loss_pos = -y * ((1 - p) ** gamma_pos) * torch.log(p + eps)
    loss_neg = -(1 - y) * (p ** gamma_neg) * torch.log(1 - p + eps)
    loss = loss_pos + loss_neg
    if weight is not None:
        loss = loss * weight[mask].float()
    return loss.mean()


def eval_loop(model, dl):
    model.eval()
    tot_e, tot_o, cnt_e, cnt_o = 0.0, 0.0, 0, 0
    correct_e, correct_o, n_e, n_o = 0, 0, 0, 0
    p_list, q_list = [], []
    with torch.no_grad():
        for Xn, Xr, y_e, y_o, w in dl:
            Xn = to_device(Xn)
            Xr = to_device(Xr)
            y_e = to_device(y_e)
            y_o = to_device(y_o)
            w = to_device(w)
            out = model(Xn, Xr)
            p, q = out["p"], out["q"]
            p_list.append(p)
            q_list.append(q)
            mask_e = binary_valid_mask(y_e)
            mask_o = binary_valid_mask(y_o)
            pw_e = compute_pos_weight(y_e, mask_e)
            pw_o = compute_pos_weight(y_o, mask_o) if mask_o.any() else None
            le = bce_with_mask(p, y_e, mask_e, pos_weight=pw_e, weight=w)
            lo = bce_with_mask(q, y_o, mask_o, pos_weight=pw_o, weight=w)
            tot_e += le.item()
            tot_o += lo.item()
            cnt_e += 1
            cnt_o += 1
            pred_e = (p >= 0.5).float()
            correct_e += (pred_e[mask_e] == y_e[mask_e]).float().sum().item()
            n_e += mask_e.sum().item()
            if mask_o.any():
                pred_o = (q >= 0.5).float()
                correct_o += (pred_o[mask_o] == y_o[mask_o]).float().sum().item()
                n_o += mask_o.sum().item()
    avg_p = torch.cat(p_list).mean().item() if p_list else 0.0
    avg_q = torch.cat(q_list).mean().item() if q_list else 0.0
    return {
        "bce_e": tot_e / max(1, cnt_e),
        "bce_o": tot_o / max(1, cnt_o),
        "acc_e": correct_e / max(1, n_e),
        "acc_o": correct_o / max(1, n_o),
        "avg_p": avg_p,
        "avg_q": avg_q,
    }


def train_loop(
    model,
    ds_train,
    ds_val,
    epochs=10,
    lr=1e-3,
    min_lr=1e-5,
    warmup_frac=0.1,
    wd=5e-4,
    alpha_o=0.5,
    tau=1e-3,
    label_smoothing=0.0,
    grad_clip=5.0,
    lambda_start=0.8,
    lambda_end=4.0,
    batch_size=256,
    val_batch_size=512,
    loss_o_type="asym_bce",
    w_neg_o=3.0,
    w_pos_o=1.0,
    gamma_pos_o=0.0,
    gamma_neg_o=2.0,
    use_entropy_reg: bool = True,
    use_lambda_schedule: bool = True,
):
    dl_train = torch.utils.data.DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=val_batch_size, shuffle=False)
    model = to_device(model)
    base_opt = torch.optim.AdamW
    opt = SAM(
        model.parameters(),
        base_optimizer=base_opt,
        lr=lr,
        weight_decay=wd,
        rho=0.05,
        adaptive=False,
    )

    def lr_lambda(step, total_steps):
        wf = int(total_steps * warmup_frac)
        if step < wf:
            return (step + 1) / max(1, wf)
        t = (step - wf) / max(1, (total_steps - wf))
        return min_lr / lr + (1 - min_lr / lr) * 0.5 * (1 + math.cos(math.pi * t))

    total_steps = epochs * len(dl_train) if len(dl_train) > 0 else 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt.base_optimizer, lr_lambda=lambda s: lr_lambda(s, total_steps)
    )

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_batches = 0
        step_in_ep = 0
        for Xn, Xr, y_e, y_o, w in dl_train:
            Xn = to_device(Xn)
            Xr = to_device(Xr)
            y_e = to_device(y_e)
            y_o = to_device(y_o)
            w = to_device(w)

            # update QRE temperature (lambda)
            if use_lambda_schedule:
                progress = ((ep - 1) * len(dl_train) + step_in_ep) / max(1, total_steps - 1)
                lam_t = lambda_start + (lambda_end - lambda_start) * progress
            else:
                lam_t = lambda_end

            with torch.no_grad():
                lam_tensor = torch.tensor(
                    lam_t,
                    device=model.qre.log_temp.device,
                    dtype=model.qre.log_temp.dtype,
                )
                model.qre.log_temp.data = inv_softplus(lam_tensor)

            out = model(Xn, Xr)
            p, q = out["p"], out["q"]

            mask_e = binary_valid_mask(y_e)
            mask_o = binary_valid_mask(y_o)
            pw_e = compute_pos_weight(y_e, mask_e)

            loss_e = bce_with_mask(
                p,
                y_e,
                mask_e,
                pos_weight=pw_e,
                weight=w,
                label_smoothing=label_smoothing,
            )

            if loss_o_type == "asym_bce":
                loss_o = bce_asym_with_mask(
                    q,
                    y_o,
                    mask_o,
                    w_neg=w_neg_o,
                    w_pos=w_pos_o,
                    weight=w,
                    label_smoothing=label_smoothing,
                )
            elif loss_o_type == "afl":
                loss_o = asymmetric_focal_with_mask(
                    q,
                    y_o,
                    mask_o,
                    gamma_pos=gamma_pos_o,
                    gamma_neg=gamma_neg_o,
                    weight=w,
                )
            else:
                pw_o = compute_pos_weight(y_o, mask_o) if mask_o.any() else None
                loss_o = bce_with_mask(
                    q,
                    y_o,
                    mask_o,
                    pos_weight=pw_o,
                    weight=w,
                    label_smoothing=label_smoothing,
                )

            Hp = -(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8)).mean()
            Hq_per = -(q * torch.log(q + 1e-8) + (1 - q) * torch.log(1 - q + 1e-8))
            mask_o_f = mask_o.float()
            Hq = (Hq_per * mask_o_f).sum() / torch.clamp(mask_o_f.sum(), min=1.0)
            entropy_term = tau * (Hp + Hq) if use_entropy_reg else 0.0

            loss = loss_e + alpha_o * loss_o - entropy_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.first_step(zero_grad=True)

            # second forward/backward for SAM
            out2 = model(Xn, Xr)
            p2, q2 = out2["p"], out2["q"]

            loss_e2 = bce_with_mask(
                p2,
                y_e,
                mask_e,
                pos_weight=pw_e,
                weight=w,
                label_smoothing=label_smoothing,
            )

            if loss_o_type == "asym_bce":
                loss_o2 = bce_asym_with_mask(
                    q2,
                    y_o,
                    mask_o,
                    w_neg=w_neg_o,
                    w_pos=w_pos_o,
                    weight=w,
                    label_smoothing=label_smoothing,
                )
            elif loss_o_type == "afl":
                loss_o2 = asymmetric_focal_with_mask(
                    q2,
                    y_o,
                    mask_o,
                    gamma_pos=gamma_pos_o,
                    gamma_neg=gamma_neg_o,
                    weight=w,
                )
            else:
                pw_o2 = compute_pos_weight(y_o, mask_o) if mask_o.any() else None
                loss_o2 = bce_with_mask(
                    q2,
                    y_o,
                    mask_o,
                    pos_weight=pw_o2,
                    weight=w,
                    label_smoothing=label_smoothing,
                )

            Hp2 = -(p2 * torch.log(p2 + 1e-8) + (1 - p2) * torch.log(1 - p2 + 1e-8)).mean()
            Hq2_per = -(q2 * torch.log(q2 + 1e-8) + (1 - q2) * torch.log(1 - q2 + 1e-8))
            Hq2 = (Hq2_per * mask_o_f).sum() / torch.clamp(mask_o_f.sum(), min=1.0)
            entropy_term2 = tau * (Hp2 + Hq2) if use_entropy_reg else 0.0

            loss2 = loss_e2 + alpha_o * loss_o2 - entropy_term2
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.second_step(zero_grad=True)

            scheduler.step()
            tr_loss += loss.item()
            n_batches += 1
            step_in_ep += 1

        val_metrics = eval_loop(model, dl_val)
        print(
            f"Epoch {ep:02d} | "
            f"train_loss={tr_loss / max(1, n_batches):.4f} | "
            f"val_e_BCE={val_metrics['bce_e']:.4f} | "
            f"val_o_BCE={val_metrics['bce_o']:.4f} | "
            f"acc_e={val_metrics['acc_e']:.4f} | "
            f"acc_o={val_metrics['acc_o']:.4f} | "
            f"avg_p={val_metrics['avg_p']:.4f} | "
            f"avg_q={val_metrics['avg_q']:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="dataN/episodes_1.csv")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--val_batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_frac", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--alpha_o", type=float, default=0.5)
    parser.add_argument("--entropy_tau", type=float, default=1e-3)
    parser.add_argument("--label_smooth", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--gate_scale", type=float, default=0.7)
    parser.add_argument("--qre_iters", type=int, default=40)
    parser.add_argument("--adv_clip", type=float, default=5.0)
    parser.add_argument("--lambda_start", type=float, default=0.8)
    parser.add_argument("--lambda_end", type=float, default=2.0)
    parser.add_argument("--v_lim", type=float, default=33.33)
    parser.add_argument("--horizon", type=float, default=6.0)
    # Ablation toggles
    parser.add_argument("--no_gating", action="store_true", help="Disable encoder gating (Ablation S1).")
    parser.add_argument("--no_entropy_reg", action="store_true", help="Disable entropy regularization (Ablation O2).")
    parser.add_argument(
        "--no_lambda_schedule",
        action="store_true",
        help="Disable lambda schedule, use fixed lambda_end (Ablation O4).",
    )
    parser.add_argument("--loss_o_type", type=str, default="asym_bce", choices=["bce", "asym_bce", "afl"])
    args = parser.parse_args()

    set_seed(args.seed)

    base_dir = os.path.dirname(args.csv) if os.path.dirname(args.csv) != "" else "."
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

    if len(ds_list) == 0:
        raise RuntimeError(f"No episodes_*.csv found under {base_dir}")

    ds_all = torch.utils.data.ConcatDataset(ds_list)
    idx_tr, idx_va = split_indices(len(ds_all), val_ratio=args.val_ratio, seed=args.seed)
    subset_tr = torch.utils.data.Subset(ds_all, idx_tr)
    subset_va = torch.utils.data.Subset(ds_all, idx_va)

    model = LaneChangeGameDelta(
        enc_hidden=args.hidden,
        enc_layers=args.layers,
        enc_dropout=args.dropout,
        gate_scale=args.gate_scale,
        qre_iters=args.qre_iters,
        adv_clip=args.adv_clip,
        v_lim=args.v_lim,
        horizon=args.horizon,
        use_gating=not args.no_gating,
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
        tau=args.entropy_tau,
        label_smoothing=args.label_smooth,
        grad_clip=args.grad_clip,
        lambda_start=args.lambda_start,
        lambda_end=args.lambda_end,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        loss_o_type=args.loss_o_type,
        use_entropy_reg=not args.no_entropy_reg,
        use_lambda_schedule=not args.no_lambda_schedule,
    )

    os.makedirs("models", exist_ok=True)
    tag = []
    if args.no_gating:
        tag.append("nogate")
    if args.no_entropy_reg:
        tag.append("noent")
    if args.no_lambda_schedule:
        tag.append("nolsch")
    tag_str = "_".join(tag) if tag else "full"
    save_path = f"models/lc_game_NG_{tag_str}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] model saved to {save_path}")
