# test_LC_game_5_baselineC2.py  # Hard best-response QRE baseline derived from test_LC_game_5.py
import os, math, argparse, random, itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam import SAM

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def to_device(x):
    return x.cuda() if torch.cuda.is_available() else x

def sp_inv(val):
    return torch.log(torch.expm1(torch.tensor(val)))

class LCEpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, normalize=True, stats=None):
        super().__init__()
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        lane_width = 3.5
        if 'lane_width' in self.df.columns:
            lane_width = self.df['lane_width'].values[0]
        self.lane_width = lane_width

        def geta(col, default=0.0):
            if col in self.df.columns:
                x = self.df[col].values
                if np.issubdtype(x.dtype, np.number):
                    return x.astype('float32')
                else:
                    return x
            else:
                return np.full(len(self.df), default, dtype='float32')

        lf_id = geta('leftFollowingId', 0.0)
        rf_id = geta('rightFollowingId', 0.0)
        lp_id = geta('leftPrecedingId', 0.0)
        rp_id = geta('rightPrecedingId', 0.0)
        hl_f  = geta('has_lf', (lf_id>0).astype('float32'))
        hr_f  = geta('has_rf', (rf_id>0).astype('float32'))
        hl_p  = geta('has_lp', (lp_id>0).astype('float32'))
        hr_p  = geta('has_rp', (rp_id>0).astype('float32'))

        left_sig  = (lf_id>0).astype('float32') + hl_f + (lp_id>0).astype('float32') + hl_p
        right_sig = (rf_id>0).astype('float32') + hr_f + (rp_id>0).astype('float32') + hr_p
        is_left = left_sig >= right_sig
        if 'side' in self.df.columns:
            side = self.df['side'].values
            is_left = (side == 'left')

        v_e   = geta('xVelocity')
        v_c   = geta('precedingXVelocity')
        ttc_c = geta('ttc')
        dhw_c = geta('dhw')
        if 'has_c_preceding' not in self.df.columns:
            has_c = (geta('precedingId', 0.0) != 0).astype('float32')
        else:
            has_c = geta('has_c_preceding', 0.0)

        left_v_f   = geta('leftPrecedingXVelocity')
        left_ttc_f = geta('ttc_left_preceding')
        left_dhw_f = geta('dhw_left_preceding')
        right_v_f   = geta('rightPrecedingXVelocity')
        right_ttc_f = geta('ttc_right_preceding')
        right_dhw_f = geta('dhw_right_preceding')

        if 'has_l_preceding' not in self.df.columns:
            has_lp = (geta('leftPrecedingId', 0.0) != 0).astype('float32')
        else:
            has_lp = geta('has_l_preceding', 0.0)
        if 'has_r_preceding' not in self.df.columns:
            has_rp = (geta('rightPrecedingId', 0.0) != 0).astype('float32')
        else:
            has_rp = geta('has_r_preceding', 0.0)

        v_f   = np.where(is_left, left_v_f, right_v_f).astype('float32')
        ttc_f = np.where(is_left, left_ttc_f, right_ttc_f).astype('float32')
        dhw_f = np.where(is_left, left_dhw_f, right_dhw_f).astype('float32')
        has_f = np.where(is_left, has_lp, has_rp).astype('float32')

        left_v_r   = geta('leftFollowingXVelocity')
        left_ttc_r = geta('ttc_left_following')
        left_dhw_r = geta('dhw_left_following')
        right_v_r   = geta('rightFollowingXVelocity')
        right_ttc_r = geta('ttc_right_following')
        right_dhw_r = geta('dhw_right_following')

        if 'has_l_following' not in self.df.columns:
            has_lf = (geta('leftFollowingId', 0.0) != 0).astype('float32')
        else:
            has_lf = geta('has_l_following', 0.0)
        if 'has_r_following' not in self.df.columns:
            has_rf = (geta('rightFollowingId', 0.0) != 0).astype('float32')
        else:
            has_rf = geta('has_r_following', 0.0)

        v_r   = np.where(is_left, left_v_r, right_v_r).astype('float32')
        ttc_r = np.where(is_left, left_ttc_r, right_ttc_r).astype('float32')
        dhw_r = np.where(is_left, left_dhw_r, right_dhw_r).astype('float32')
        has_r = np.where(is_left, has_lf, has_rf).astype('float32')

        lane_w = np.full(len(self.df), lane_width, dtype='float32')

        X_raw = np.stack([v_e, v_c, ttc_c, dhw_c,
                          v_f, ttc_f, dhw_f,
                          v_r, ttc_r, dhw_r,
                          has_c, has_f, has_r, lane_w], axis=1).astype('float32')
        if normalize:
            if stats is None:
                self.mu = X_raw.mean(axis=0)
                self.std = X_raw.std(axis=0) + 1e-6
            else:
                self.mu, self.std = stats
            X_norm = (X_raw - self.mu) / self.std
        else:
            self.mu, self.std = None, None
            X_norm = X_raw

        self.X = torch.from_numpy(X_norm.astype('float32'))
        self.X_raw = torch.from_numpy(X_raw.astype('float32'))

        self.y_e = torch.from_numpy(geta('y_e', 0.0))
        self.y_o = torch.from_numpy(geta('y_o', -1.0))

        self.weight = torch.from_numpy(geta('sample_weight', 1.0))

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        return self.X[i], self.X_raw[i], self.y_e[i], self.y_o[i], self.weight[i]

class SafetyMaps(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(2.0)))
        self.log_ds  = nn.Parameter(torch.tensor(math.log(5.0)))
        self.k_ttc   = nn.Parameter(torch.tensor(2.0))
        self.k_dhw   = nn.Parameter(torch.tensor(0.8))

    def phi(self, ttc):
        tau = torch.exp(self.log_tau)
        k   = F.softplus(self.k_ttc)
        return torch.sigmoid(k * (ttc - tau))

    def psi(self, dhw):
        ds = torch.exp(self.log_ds)
        k  = F.softplus(self.k_dhw)
        return torch.sigmoid(k * (dhw - ds))

class PayoffBuilderDelta(nn.Module):
    def __init__(self, gate_scale=0.25, v_lim=None, horizon=6.0):
        super().__init__()
        self.sm = SafetyMaps()
        self.w_e_logits = nn.Parameter(torch.zeros(4))
        self.w_o_logits = nn.Parameter(torch.zeros(4))
        self.log_wC_lat = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_wC_lon = nn.Parameter(torch.tensor(math.log(1.0)))
        self.alpha_sr   = nn.Parameter(torch.tensor(0.5))
        self.log_kappa_lat = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_c_rec  = nn.Parameter(torch.tensor(math.log(1.0)))
        self.log_Tmax   = nn.Parameter(torch.tensor(math.log(horizon)))
        self.a_t = nn.Parameter(torch.tensor(0.0))
        self.b_t = nn.Parameter(torch.tensor(1.5))
        self.v_lim = None if v_lim is None or v_lim <= 0 else float(v_lim)
        self.T_max = horizon
        self.gate_scale = gate_scale

    def forward(self, X_raw, gates=None):
        v_e, v_c, ttc_c, dhw_c, v_f, ttc_f, dhw_f, v_r, ttc_r, dhw_r, has_c, has_f, has_r, lane_w = X_raw.unbind(dim=1)

        def apply_has(x, h):
            return h * x + (1.0 - h)

        phi_f = apply_has(self.sm.phi(ttc_f), has_f)
        psi_f = apply_has(self.sm.psi(dhw_f), has_f)
        phi_r = apply_has(self.sm.phi(ttc_r), has_r)
        psi_r = apply_has(self.sm.psi(dhw_r), has_r)
        phi_c = apply_has(self.sm.phi(ttc_c), has_c)
        psi_c = apply_has(self.sm.psi(dhw_c), has_c)

        w_e = F.softplus(self.w_e_logits)
        w_o = F.softplus(self.w_o_logits)

        if gates is not None:
            g = 1.0 + self.gate_scale * torch.tanh(gates)
            g_e = g[:, :4]
            g_o = g[:, 4:]
            w_e = w_e * g_e
            w_o = w_o * g_o

        wSe, wEe, wCe, wRe = w_e.unbind(dim=-1)
        wSo, wEo, wCo, wRo = w_o.unbind(dim=-1)

        vlim = self.v_lim if self.v_lim is not None else 1e6
        v_future_cur = torch.where(has_c > 0.5, torch.minimum(v_c, torch.full_like(v_c, vlim)), torch.full_like(v_c, vlim))
        v_future_tar = torch.where(has_f > 0.5, torch.minimum(v_f, torch.full_like(v_f, vlim)), torch.full_like(v_f, vlim))

        alpha_sr = torch.sigmoid(self.alpha_sr)
        S_e_C = alpha_sr * (phi_f + psi_f) + (1.0 - alpha_sr) * (phi_r + psi_r)
        S_e_K = phi_c + psi_c
        dS_e = S_e_C - S_e_K

        dE_e = v_future_tar - v_future_cur

        T_max = torch.exp(self.log_Tmax)  # 标量 tensor
        T_lc_raw = self.a_t * v_e + self.b_t  # [B]

        # 先只做下界 clamp
        T_lc = torch.clamp(T_lc_raw, min=1.0)
        # 再用 tensor 上界裁一下
        T_lc = torch.minimum(T_lc, T_max)

        lane_w_eff = torch.clamp(lane_w, min=2.5, max=5.0)
        kappa_lat = torch.exp(self.log_kappa_lat)
        a_y = kappa_lat * lane_w_eff / (T_lc ** 2 + 1e-6)

        a_x_C = (v_future_tar - v_e) / (T_lc + 1e-6)
        a_x_S = (v_future_cur - v_e) / (T_lc + 1e-6)

        wC_lat = torch.exp(self.log_wC_lat)
        wC_lon = torch.exp(self.log_wC_lon)

        C_e_C = wC_lat * a_y ** 2 + wC_lon * a_x_C ** 2
        C_e_S = wC_lon * a_x_S ** 2
        dC_e = -(C_e_C - C_e_S)

        succ_Y = 0.5 * (phi_r + psi_r)
        succ_N = 0.8 * succ_Y

        c_rec = torch.exp(self.log_c_rec)

        risk_C_Y = (1.0 - succ_Y) * c_rec
        risk_C_N = (1.0 - succ_N) * c_rec

        Ue_S_N = torch.zeros_like(dS_e)
        Ue_S_Y = torch.zeros_like(dS_e)
        Ue_C_Y = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_Y
        Ue_C_N = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_N

        A = torch.stack([
            torch.stack([Ue_S_N, Ue_S_Y], dim=-1),
            torch.stack([Ue_C_N, Ue_C_Y], dim=-1)
        ], dim=1)

        safe_Y = succ_Y
        safe_N = succ_N

        v_r_future_Y = v_r - 1.0
        v_r_future_N = v_r + 1.0

        dE_opp_Y = v_r_future_N - v_r_future_Y

        a_x_o_Y = (v_r_future_Y - v_r) / (T_lc + 1e-6)
        a_x_o_N = (v_r_future_N - v_r) / (T_lc + 1e-6)

        C_o_Y = wC_lon * a_x_o_Y ** 2
        C_o_N = wC_lon * a_x_o_N ** 2

        risk_o_CN = (1.0 - safe_N) * c_rec
        risk_o_CY = (1.0 - safe_Y) * c_rec

        S_o_Y = safe_Y
        S_o_N = safe_N

        Uo_N_S = torch.zeros_like(S_o_Y)
        Uo_Y_S = torch.zeros_like(S_o_Y)

        Uo_N_C = wSo * S_o_N - wRo * risk_o_CN - wCo * C_o_N
        Uo_Y_C = wSo * S_o_Y + wEo * dE_opp_Y - wRo * risk_o_CY - wCo * C_o_Y

        B00 = Uo_N_S
        B01 = Uo_Y_S
        B10 = Uo_N_C
        B11 = Uo_Y_C

        B = torch.stack([
            torch.stack([B00, B01], dim=-1),
            torch.stack([B10, B11], dim=-1)
        ], dim=1)

        return A, B

class MLPEncoder(nn.Module):
    def __init__(self, in_dim=14, out_dim=8, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        mods = []
        for i in range(len(dims) - 2):
            mods.append(nn.Linear(dims[i], dims[i+1]))
            mods.append(nn.ReLU())
            if dropout > 0.0:
                mods.append(nn.Dropout(dropout))
        mods.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)

class QRELayer(nn.Module):
    """
    Hard (or near-hard) best-response QRE layer for the 2x2 game.

    This baseline fixes the rationality parameter lambda to a large
    constant value (default 50.0) and does NOT learn or schedule it.
    The forward pass iteratively applies best responses using a
    high-temperature logistic, which is a smooth approximation to
    hard argmax.
    """
    def __init__(self, iters=40, adv_clip=5.0, lam=50.0):
        super().__init__()
        self.iters = iters
        self.adv_clip = adv_clip
        self.lam = lam

    def forward(self, A, B):
        """
        A, B: shape [B, 2, 2]
        Returns:
            p: shape [B]  (ego change probability)
            q: shape [B]  (opponent yield probability)
            joint: shape [B, 4] in order [S,N], [S,Y], [C,N], [C,Y]
        """
        lam = float(self.lam)
        Bsz = A.shape[0]
        device = A.device  # kept for consistency, currently unused

        # initialise strategies at 0.5
        p = A.new_full((Bsz,), 0.5)
        q = A.new_full((Bsz,), 0.5)

        for _ in range(self.iters):
            # ego advantage: U(C) - U(S)
            Ue_C = q * A[:, 1, 1] + (1.0 - q) * A[:, 1, 0]
            Ue_S = q * A[:, 0, 1] + (1.0 - q) * A[:, 0, 0]
            adv_e = torch.clamp(Ue_C - Ue_S, -self.adv_clip, self.adv_clip)
            p = torch.sigmoid(lam * adv_e)

            # opponent advantage: U(Y) - U(N)
            Uo_Y = p * B[:, 1, 1] + (1.0 - p) * B[:, 0, 1]
            Uo_N = p * B[:, 1, 0] + (1.0 - p) * B[:, 0, 0]
            adv_o = torch.clamp(Uo_Y - Uo_N, -self.adv_clip, self.adv_clip)
            q = torch.sigmoid(lam * adv_o)

        joint = torch.stack([
            (1.0 - p) * (1.0 - q),  # S, N
            (1.0 - p) * q,          # S, Y
            p * (1.0 - q),          # C, N
            p * q                   # C, Y
        ], dim=-1)
        return p, q, joint

class LaneChangeGameDelta(nn.Module):
    def __init__(self, enc_hidden=64, enc_layers=2, enc_dropout=0.0, gate_scale=0.25, qre_iters=40, adv_clip=5.0, v_lim=None, horizon=6.0):
        super().__init__()
        self.encoder = MLPEncoder(in_dim=14, out_dim=8, hidden=enc_hidden, layers=enc_layers, dropout=enc_dropout)
        self.payoff = PayoffBuilderDelta(gate_scale=gate_scale, v_lim=v_lim, horizon=horizon)
        self.qre = QRELayer(iters=qre_iters, adv_clip=adv_clip)

    def forward(self, X_norm, X_raw):
        gates = self.encoder(X_norm)
        A, B = self.payoff(X_raw, gates=gates)
        p, q, joint = self.qre(A, B)
        return {'p': p, 'q': q, 'joint': joint, 'A': A, 'B': B}

def bce_with_mask(pred, target, mask, pos_weight=None, weight=None, label_smoothing=0.0):
    pred   = pred[mask].clamp(1e-6, 1-1e-6)
    target = target[mask].float()
    if label_smoothing>0.0:
        target = target*(1.0-label_smoothing) + 0.5*label_smoothing
    if weight is None:
        weight = torch.ones_like(pred)
    else:
        weight = weight[mask].float()
    if pred.numel() == 0:
        return torch.tensor(0., device=target.device, requires_grad=True)
    if pos_weight is not None:
        if not torch.is_tensor(pos_weight):
            pos_weight = torch.tensor(pos_weight, device=pred.device, dtype=pred.dtype)
        eff_w = (1.0 - target) + pos_weight * target
        weight = weight * eff_w
    loss = F.binary_cross_entropy(pred, target, weight=weight, reduction='mean')
    return loss

def compute_pos_weight(y):
    pos = (y==1).sum().item()
    neg = (y==0).sum().item()
    if pos==0: return None
    return torch.tensor(neg/max(1,pos), dtype=torch.float32, device=y.device)

def split_indices(n, val_ratio=0.2, seed=42):
    idx = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    k = int(n * (1 - val_ratio))
    return idx[:k], idx[k:]

def inv_softplus(y, eps=1e-6):
    y = torch.clamp(y, min=eps)
    return torch.log(torch.exp(y) - 1.0)

def binary_valid_mask(y):
    return (y >= 0) & (y <= 1) & (~torch.isnan(y))

def bce_asym_with_mask(pred, target, mask, w_neg=1.0, w_pos=1.0, weight=None, label_smoothing=0.0):
    pred   = pred[mask].clamp(1e-6, 1-1e-6)
    target = target[mask].float()
    if label_smoothing>0.0:
        target = target*(1.0-label_smoothing) + 0.5*label_smoothing
    if pred.numel() == 0:
        return torch.tensor(0., device=target.device, requires_grad=True)
    w_neg = torch.as_tensor(w_neg, device=pred.device, dtype=pred.dtype)
    w_pos = torch.as_tensor(w_pos, device=pred.device, dtype=pred.dtype)
    cls_w = torch.where(target > 0.5, w_pos, w_neg)
    if weight is not None:
        cls_w = cls_w * weight[mask].float()
    loss = F.binary_cross_entropy(pred, target, weight=cls_w, reduction='mean')
    return loss

def asymmetric_focal_with_mask(pred, target, mask, gamma_pos=0.0, gamma_neg=2.0, weight=None, eps=1e-8):
    p = pred[mask].clamp(1e-6, 1-1e-6)
    y = target[mask].float()
    if p.numel() == 0:
        return torch.tensor(0., device=target.device, requires_grad=True)
    if weight is None:
        weight_mask = torch.ones_like(p)
    else:
        weight_mask = weight[mask].float()
    loss_pos = - y * ((1 - p) ** gamma_pos) * torch.log(p + eps)
    loss_neg = - (1 - y) * (p ** gamma_neg) * torch.log(1 - p + eps)
    loss = loss_pos + loss_neg
    if weight is not None:
        loss = loss * weight_mask
    return loss.mean()

def train_loop(model, ds_train, ds_val, epochs=10, lr=1e-3, min_lr=1e-5, warmup_frac=0.1, wd=5e-4,
               alpha_o=0.5, tau=1e-3, label_smoothing=0.0, grad_clip=5.0,
               lambda_start=0.8, lambda_end=4.0, batch_size=256, val_batch_size=512,
               loss_o_type='asym_bce', w_neg_o=3.0, w_pos_o=1.0, gamma_pos_o=0.0, gamma_neg_o=2.0):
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
        adaptive=False
    )

    def lr_lambda(step, total_steps):
        warmup_steps = int(warmup_frac * total_steps)
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    total_steps = epochs * len(dl_train)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt.base_optimizer, lr_lambda=lambda s: lr_lambda(s, total_steps))

    best_e = float('inf')
    best_state = None

    for ep in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        n_batches = 0
        step_in_ep = 0
        for Xn, Xr, y_e, y_o, w in dl_train:
            Xn, Xr, y_e, y_o, w = to_device(Xn), to_device(Xr), to_device(y_e), to_device(y_o), to_device(w)

            out = model(Xn, Xr)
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

            Hp = -(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8)).mean()
            Hq_per = -(q * torch.log(q + 1e-8) + (1 - q) * torch.log(1 - q + 1e-8))
            mask_o_f = mask_o.float()
            Hq = (Hq_per * mask_o_f).sum() / torch.clamp(mask_o_f.sum(), min=1.0)

            loss = loss_e + alpha_o * loss_o - tau * (Hp + Hq)

            for p_param in model.parameters():
                if p_param.grad is not None:
                    p_param.grad.detach_()
                    p_param.grad.zero_()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.first_step(zero_grad=True)

            out2 = model(Xn, Xr)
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

            Hp2 = -(p2 * torch.log(p2 + 1e-8) + (1 - p2) * torch.log(1 - p2 + 1e-8)).mean()
            Hq2_per = -(q2 * torch.log(q2 + 1e-8) + (1 - q2) * torch.log(1 - q2 + 1e-8))
            mask_o_f2 = mask_o.float()
            Hq2 = (Hq2_per * mask_o_f2).sum() / torch.clamp(mask_o_f2.sum(), min=1.0)

            loss2 = loss_e2 + alpha_o * loss_o2 - tau * (Hp2 + Hq2)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.second_step(zero_grad=True)
            scheduler.step()
            tr_loss += loss.item()
            n_batches += 1
            step_in_ep += 1

        val_metrics = eval_loop(model, dl_val)
        print(f"Epoch {ep:02d} | train_loss={tr_loss/max(1,n_batches):.4f} "
              f"| val_e_BCE={val_metrics['bce_e']:.4f} val_o_BCE={val_metrics['bce_o']:.4f} "
              f"| acc_e={val_metrics['acc_e']:.4f} acc_o={val_metrics['acc_o']:.4f} "
              f"| avg_p={val_metrics['avg_p']:.3f} avg_q={val_metrics['avg_q']:.3f}")
        if val_metrics['bce_e'] < best_e:
            best_e = val_metrics['bce_e']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(next(model.parameters()).device) for k, v in best_state.items()})

def eval_loop(model, dl):
    model.eval()
    tot_e, tot_o = 0.0, 0.0
    cnt_e, cnt_o = 0, 0
    correct_e, correct_o = 0, 0
    n_e, n_o = 0, 0
    p_list, q_list = [], []
    with torch.no_grad():
        for Xn, Xr, y_e, y_o, w in dl:
            Xn, Xr, y_e, y_o, w = to_device(Xn), to_device(Xr), to_device(y_e), to_device(y_o), to_device(w)
            out = model(Xn, Xr)
            p, q = out['p'], out['q']
            mask_e = binary_valid_mask(y_e)
            mask_o = binary_valid_mask(y_o)
            pw_e = compute_pos_weight(y_e)
            loss_e = bce_with_mask(p, y_e, mask_e, pos_weight=pw_e, weight=w)
            if mask_e.any():
                tot_e += loss_e.item() * mask_e.float().sum().item()
                cnt_e += mask_e.float().sum().item()
                pred_e = (p[mask_e] > 0.5).long()
                correct_e += (pred_e == y_e[mask_e].long()).sum().item()
                n_e += mask_e.float().sum().item()
            if mask_o.any():
                pw_o = compute_pos_weight(y_o[mask_o])
                loss_o = bce_with_mask(q, y_o, mask_o, pos_weight=pw_o, weight=w)
                tot_o += loss_o.item() * mask_o.float().sum().item()
                cnt_o += mask_o.float().sum().item()
                pred_o = (q[mask_o] > 0.5).long()
                correct_o += (pred_o == y_o[mask_o].long()).sum().item()
                n_o += mask_o.float().sum().item()
            p_list.append(p.detach().cpu())
            q_list.append(q.detach().cpu())
    return {
        'bce_e': tot_e/max(1,cnt_e),
        'bce_o': tot_o/max(1,cnt_o),
        'acc_e': correct_e/max(1,n_e),
        'acc_o': correct_o/max(1,n_o),
        'avg_p': torch.cat(p_list).mean().item(),
        'avg_q': torch.cat(q_list).mean().item(),
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='dataN/episodes_1.csv')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--val_batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--min_lr', type=float, default=3e-5)
    parser.add_argument('--warmup_frac', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha_o', type=float, default=0.5)
    parser.add_argument('--entropy_tau', type=float, default=1e-3)
    parser.add_argument('--label_smooth', type=float, default=0.05)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--gate_scale', type=float, default=0.7)
    parser.add_argument('--qre_iters', type=int, default=40)
    parser.add_argument('--adv_clip', type=float, default=5.0)
    parser.add_argument('--lambda_start', type=float, default=0.8)
    parser.add_argument('--lambda_end', type=float, default=2.0)
    parser.add_argument('--v_lim', type=float, default=33.33)
    parser.add_argument('--horizon', type=float, default=6.0)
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
        horizon=args.horizon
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
        val_batch_size=args.val_batch_size
    )

    os.makedirs("models", exist_ok=True)
    save_path = "models/lc_nash_NG.pth"
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] model saved to {save_path}")
