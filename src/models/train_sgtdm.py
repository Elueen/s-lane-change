# test_lc_game_delta.py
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

class LCEpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, normalize=True, stats=None):
        df = pd.read_csv(csv_path).reset_index(drop=True)
        self.df = df
        def geta(name, default=0.0):
            if name in df.columns: return df[name].values.astype('float32')
            return np.full(len(df), default, dtype='float32')
        lf_id = geta('leftFollowingId', 0.0)
        rf_id = geta('rightFollowingId', 0.0)
        hl_f = geta('has_left_following', 0.0)
        hr_f = geta('has_right_following', 0.0)
        lp_id = geta('leftPrecedingId', 0.0)
        rp_id = geta('rightPrecedingId', 0.0)
        hl_p = geta('has_left_preceding', 0.0)
        hr_p = geta('has_right_preceding', 0.0)
        left_sig = (lf_id>0).astype('float32') + hl_f + (lp_id>0).astype('float32') + hl_p
        right_sig= (rf_id>0).astype('float32') + hr_f + (rp_id>0).astype('float32') + hr_p
        is_left = left_sig >= right_sig
        if 'side' in df.columns:
            is_left = (df['side'].values == 'left')
        def pick(colL, colR, default=0.0):
            aL = geta(colL, default); aR = geta(colR, default)
            return np.where(is_left, aL, aR).astype('float32')
        v_e   = geta('xVelocity', 0.0)
        v_c   = geta('precedingXVelocity', 0.0)
        ttc_c = geta('ttc', 0.0)
        dhw_c = geta('dhw', 0.0)
        has_c = geta('has_c_preceding', 0.0)
        if 'has_c_preceding' not in df.columns:
            has_c = (geta('precedingId',0.0)!=0).astype('float32')
        v_f   = pick('leftPreceding_V','rightPreceding_V',0.0)
        ttc_f = pick('leftPreceding_TTC','rightPreceding_TTC',0.0)
        dhw_f = pick('leftPreceding_DHW','rightPreceding_DHW',0.0)
        v_r   = pick('leftFollowing_V','rightFollowing_V',0.0)
        ttc_r = pick('leftFollowing_TTC','rightFollowing_TTC',0.0)
        dhw_r = pick('leftFollowing_DHW','rightFollowing_DHW',0.0)
        has_f = pick('has_left_preceding','has_right_preceding',0.0)
        has_r = pick('has_left_following','has_right_following',0.0)
        lane_w= geta('lane_width', 3.7)
        X_raw = np.stack([v_e, v_c, ttc_c, dhw_c,
                          v_f, ttc_f, dhw_f,
                          v_r, ttc_r, dhw_r,
                          has_c, has_f, has_r, lane_w], axis=1).astype('float32')
        self.mu = None; self.std = None
        X = X_raw.copy()
        if normalize:
            if stats is None:
                self.mu = X.mean(0).astype('float32')
                self.std= (X.std(0)+1e-6).astype('float32')
            else:
                self.mu, self.std = stats
            X = (X - self.mu)/self.std
        self.X = torch.from_numpy(X)
        self.X_raw = torch.from_numpy(X_raw)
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
        self.safe_fill = nn.Parameter(torch.tensor(0.7))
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
        self.wC_lat = nn.Parameter(torch.tensor(0.1))
        self.wC_lon = nn.Parameter(torch.tensor(0.1))
        self.c_rec = nn.Parameter(torch.tensor(1.0))
        self.c_opp = nn.Parameter(torch.tensor(1.0))
        self.alpha_sr = nn.Parameter(torch.tensor(0.5))
        self.a_t = nn.Parameter(torch.tensor(0.02))
        self.b_t = nn.Parameter(torch.tensor(1.5))
        self.kappa_lat = nn.Parameter(torch.tensor(1.0))
        self.log_tau_v = nn.Parameter(torch.tensor(math.log(2.0)))
        self.k_succ = nn.Parameter(torch.tensor(3.0))
        self.b_succ = nn.Parameter(torch.tensor(1.0))
        self.v_lim = None if v_lim is None else float(v_lim)
        self.T_max = horizon
        self.gate_scale = gate_scale

    def forward(self, X_raw, gates=None):
        v_e, v_c, ttc_c, dhw_c, v_f, ttc_f, dhw_f, v_r, ttc_r, dhw_r, has_c, has_f, has_r, lane_w = X_raw.unbind(dim=1)
        fill = torch.sigmoid(self.sm.safe_fill)
        def apply_has(x, h):
            return h * x + (1.0 - h) * fill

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
            g_o = g[:, 4:8]
            w_e = w_e.unsqueeze(0) * g_e
            w_o = w_o.unsqueeze(0) * g_o
        else:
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

        if self.v_lim is None or self.v_lim <= 0:
            vlim = torch.full_like(v_e, 33.33)
        else:
            vlim = torch.full_like(v_e, self.v_lim)

        v_future_cur = torch.where(has_c > 0.5, torch.minimum(vlim, v_c), v_e)
        v_future_tar = torch.where(has_f > 0.5, torch.minimum(vlim, v_f), v_e)

        S_e_C = self.alpha_sr * (phi_f + psi_f) + (1.0 - self.alpha_sr) * (phi_r + psi_r)
        S_e_K = (phi_c + psi_c)
        dS_e = S_e_C - S_e_K

        tau_v = torch.exp(self.log_tau_v)
        H = torch.clamp(torch.as_tensor(self.T_max, dtype=v_e.dtype, device=v_e.device), min=1e-3)
        T_lc = torch.clamp(self.a_t * v_e + self.b_t, 1.0, self.T_max)
        Dt = 0.5 * T_lc
        eps = 1e-6

        term_S = 1.0 - (tau_v / H) * (1.0 - torch.exp(-H / tau_v))
        vbar_S = v_e + (v_future_cur - v_e) * term_S

        H_eff = torch.clamp(H - Dt, min=eps)
        term_tail = 1.0 - (tau_v / H_eff) * (1.0 - torch.exp(-H_eff / tau_v))
        vbar_tail = v_e + (v_future_tar - v_e) * term_tail
        vbar_C = (Dt / H) * v_e + (H_eff / H) * vbar_tail

        dE_e = vbar_C - vbar_S

        ay = self.kappa_lat * lane_w / (T_lc**2 + eps)
        ax_C = (v_future_tar - v_e) / (T_lc + eps)
        ax_S = (v_future_cur - v_e) / (T_lc + eps)
        C_e_C = F.softplus(self.wC_lat) * (ay ** 2) + F.softplus(self.wC_lon) * (ax_C ** 2)
        C_e_S = F.softplus(self.wC_lon) * (ax_S ** 2)
        dC_e  = -(C_e_C - C_e_S)

        succ_Y = 0.5 * (phi_r + psi_r)
        succ_N = torch.sigmoid(self.k_succ * ((phi_r + psi_r) - self.b_succ))
        risk_C_Y = (1.0 - succ_Y) * F.softplus(self.c_rec)
        risk_C_N = (1.0 - succ_N) * F.softplus(self.c_rec)

        Ue_S_N = torch.zeros_like(dS_e)
        Ue_S_Y = torch.zeros_like(dS_e)
        Ue_C_Y = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_Y
        Ue_C_N = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_N

        S_o_Y = (phi_r + psi_r)
        S_o_N = S_o_Y - torch.sigmoid(self.b_succ)
        dE_opp_Y = - (v_e - v_r).clamp(min=0.0) * has_r
        rear_term = ((1.0 - phi_r) + (1.0 - psi_r)) * has_r
        risk_o_CN = F.softplus(self.c_opp) * rear_term
        risk_o_CY = 0.5 * risk_o_CN

        B00 = torch.zeros_like(S_o_Y)
        B01 = torch.zeros_like(S_o_Y)
        B10 = wSo * S_o_N - wRo * risk_o_CN
        B11 = wSo * S_o_Y + wEo * dE_opp_Y - wRo * risk_o_CY

        A = torch.stack([
            torch.stack([Ue_S_N, Ue_S_Y], dim=-1),
            torch.stack([Ue_C_N, Ue_C_Y], dim=-1)
        ], dim=1)
        B = torch.stack([
            torch.stack([B00, B01], dim=-1),
            torch.stack([B10, B11], dim=-1)
        ], dim=1)
        return A, B

class MLPEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        blocks = []
        d = in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.SiLU()]
            if dropout>0: blocks += [nn.Dropout(dropout)]
            d = hidden
        blocks += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*blocks)
    def forward(self, x):
        return self.net(x)

class QRELayer(nn.Module):
    def __init__(self, iters=40, adv_clip=10.0):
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
            Ue_C = q*A[:,1,1] + (1-q)*A[:,1,0]
            Ue_S = q*A[:,0,1] + (1-q)*A[:,0,0]
            adv_e = torch.clamp(Ue_C - Ue_S, -self.adv_clip, self.adv_clip)
            p = torch.sigmoid(lam * adv_e)
            Uo_Y = p*B[:,1,1] + (1-p)*B[:,0,1]
            Uo_N = p*B[:,1,0] + (1-p)*B[:,0,0]
            adv_o = torch.clamp(Uo_Y - Uo_N, -self.adv_clip, self.adv_clip)
            q = torch.sigmoid(lam * adv_o)
        joint = torch.stack([(1-p)*(1-q), (1-p)*q, p*(1-q), p*q], dim=-1)
        return p, q, joint


class LaneChangeGameDelta(nn.Module):
    def __init__(self, enc_hidden=64, enc_layers=2, enc_dropout=0.0, gate_scale=0.25, qre_iters=40, adv_clip=10.0, v_lim=None, horizon=6.0):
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


def binary_valid_mask(y):
    return ((y == 0) | (y == 1)) & (~torch.isnan(y))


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
    return torch.log(torch.expm1(y))


def binary_valid_mask(y):
    return ((y == 0) | (y == 1)) & (~torch.isnan(y))


def bce_asym_with_mask(pred, target, mask, w_neg=1.0, w_pos=1.0, weight=None, label_smoothing=0.0):
    pred   = pred[mask].clamp(1e-6, 1-1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return torch.tensor(0., device=pred.device, requires_grad=True)
    if label_smoothing > 0.0:
        target = target*(1.0-label_smoothing) + 0.5*label_smoothing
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
        return torch.tensor(0., device=pred.device, requires_grad=True)
    loss_pos = - y * ((1 - p) ** gamma_pos) * torch.log(p + eps)
    loss_neg = - (1 - y) * (p ** gamma_neg) * torch.log(1 - p + eps)
    loss = loss_pos + loss_neg
    if weight is not None:
        loss = loss * weight[mask].float()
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
        wf = int(total_steps*warmup_frac)
        if step < wf:
            return (step+1)/max(1,wf)
        t = (step - wf)/max(1,(total_steps-wf))
        return min_lr/lr + (1 - min_lr/lr) * 0.5*(1+math.cos(math.pi*t))
    total_steps = epochs*len(dl_train) if len(dl_train) > 0 else 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt.base_optimizer, lr_lambda=lambda s: lr_lambda(s, total_steps))
    best_e = float('inf'); best_state = None

    for ep in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        n_batches = 0
        step_in_ep = 0
        for Xn, Xr, y_e, y_o, w in dl_train:
            Xn, Xr, y_e, y_o, w = to_device(Xn), to_device(Xr), to_device(y_e), to_device(y_o), to_device(w)
            progress = ((ep-1)*len(dl_train)+step_in_ep)/max(1,total_steps-1)
            lam_t = lambda_start + (lambda_end - lambda_start)*progress
            with torch.no_grad():
                model.qre.log_temp.data = inv_softplus(torch.tensor(lam_t, device=model.qre.log_temp.device, dtype=model.qre.log_temp.dtype))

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

            Hp = -(p*torch.log(p+1e-8) + (1-p)*torch.log(1-p+1e-8)).mean()
            Hq_per = -(q * torch.log(q + 1e-8) + (1 - q) * torch.log(1 - q + 1e-8))
            mask_o_f = mask_o.float()
            Hq = (Hq_per * mask_o_f).sum() / torch.clamp(mask_o_f.sum(), min=1.0)

            loss = loss_e + alpha_o*loss_o - tau*(Hp+Hq)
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
        print(f"Epoch {ep:02d} | train_loss={tr_loss/max(1,n_batches):.4f} | val_e_BCE={val_metrics['bce_e']:.4f} acc_e={val_metrics['acc_e']:.3f} | val_o_BCE={val_metrics['bce_o']:.4f} acc_o={val_metrics['acc_o']:.3f} | avg_p={val_metrics['avg_p']:.3f} avg_q={val_metrics['avg_q']:.3f}")
        if val_metrics['bce_e'] < best_e:
            best_e = val_metrics['bce_e']
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(next(model.parameters()).device) for k,v in best_state.items()})


def eval_loop(model, dl):
    model.eval()
    tot_e, tot_o, cnt_e, cnt_o = 0.0, 0.0, 0, 0
    correct_e, correct_o, n_e, n_o = 0, 0, 0, 0
    p_list, q_list = [], []
    with torch.no_grad():
        for Xn, Xr, y_e, y_o, w in dl:
            Xn, Xr, y_e, y_o, w = to_device(Xn), to_device(Xr), to_device(y_e), to_device(y_o), to_device(w)
            out = model(Xn, Xr)
            p, q = out['p'], out['q']
            p_list.append(p); q_list.append(q)
            mask_e = binary_valid_mask(y_e)
            mask_o = binary_valid_mask(y_o)
            le = bce_with_mask(p, y_e, mask_e, pos_weight=None, weight=w)
            lo = bce_with_mask(q, y_o, mask_o, pos_weight=None, weight=w)
            tot_e += le.item(); cnt_e += 1
            tot_o += lo.item(); cnt_o += 1
            pred_e = (p >= 0.5).float()
            correct_e += ((pred_e[mask_e] == y_e[mask_e]).float()).sum().item()
            n_e += mask_e.sum().item()
            if mask_o.any():
                pred_o = (q >= 0.5).float()
                correct_o += ((pred_o[mask_o] == y_o[mask_o]).float()).sum().item()
                n_o += mask_o.sum().item()
    return {
        'bce_e': tot_e/max(1,cnt_e),
        'bce_o': tot_o/max(1,cnt_o),
        'acc_e': correct_e/max(1,n_e),
        'acc_o': correct_o/max(1,n_o),
        'avg_p': torch.cat(p_list).mean().item(),
        'avg_q': torch.cat(p_list).new_tensor(torch.cat(q_list)).mean().item() if len(q_list)>0 else float('nan'),
    }

def run_once(args):
    set_seed(args.seed)
    ds_all = LCEpisodeDataset(args.csv, normalize=True)
    mu_std = (ds_all.mu, ds_all.std) if ds_all.mu is not None else None
    idx_tr, idx_va = split_indices(len(ds_all), val_ratio=args.val_ratio, seed=args.seed)
    subset_tr = torch.utils.data.Subset(LCEpisodeDataset(args.csv, normalize=True, stats=mu_std), idx_tr)
    subset_va = torch.utils.data.Subset(LCEpisodeDataset(args.csv, normalize=True, stats=mu_std), idx_va)
    model = LaneChangeGameDelta(enc_hidden=args.hidden, enc_layers=args.layers, enc_dropout=args.dropout, gate_scale=args.gate_scale, qre_iters=args.qre_iters, adv_clip=args.adv_clip, v_lim=args.v_lim, horizon=args.horizon)
    print("Num samples:", len(ds_all), "| Train:", len(subset_tr), "Val:", len(subset_va))
    train_loop(model, subset_tr, subset_va, epochs=args.epochs, lr=args.lr, min_lr=args.min_lr, warmup_frac=args.warmup_frac, wd=args.weight_decay, alpha_o=args.alpha_o, tau=args.entropy_tau, label_smoothing=args.label_smooth, grad_clip=args.grad_clip, lambda_start=args.lambda_start, lambda_end=args.lambda_end, batch_size=args.batch_size, val_batch_size=args.val_batch_size)
    dl_all = torch.utils.data.DataLoader(torch.utils.data.Subset(LCEpisodeDataset(args.csv, normalize=True, stats=mu_std), np.arange(len(ds_all))), batch_size=args.val_batch_size, shuffle=False)
    metrics = eval_loop(model, dl_all)
    print(f"ALL | e_BCE={metrics['bce_e']:.4f} acc_e={metrics['acc_e']:.3f} | o_BCE={metrics['bce_o']:.4f} acc_o={metrics['acc_o']:.3f} | avg_p={metrics['avg_p']:.3f} avg_q={metrics['avg_q']:.3f}")
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='dataN/episodes_1.csv')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--val_batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--min_lr', type=float, default=3e-5)
    parser.add_argument('--warmup_frac', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha_o', type=float, default=0.2)
    parser.add_argument('--entropy_tau', type=float, default=1e-3)
    parser.add_argument('--label_smooth', type=float, default=0.05)
    parser.add_argument('--grad_clip', type=float, default=5.0)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--gate_scale', type=float, default=0.35)
    parser.add_argument('--qre_iters', type=int, default=40)
    parser.add_argument('--adv_clip', type=float, default=10.0)
    parser.add_argument('--lambda_start', type=float, default=0.8)
    parser.add_argument('--lambda_end', type=float, default=6.0)
    parser.add_argument('--v_lim', type=float, default=33.33)
    parser.add_argument('--horizon', type=float, default=6.0)
    parser.add_argument('--grid', action='store_true')
    args = parser.parse_args()

    if not args.grid:
        metrics = run_once(args)
    else:
        lr_list = [1e-2]
        alpha_list = [0.4, 0.5, 0.6]
        lambda_end_list = [4.0]
        gate_scale_list = [0.35, 0.5, 0.7]
        hidden_list = [64]
        layers_list = [2]
        dropout_list = [0.0]
        vlim_list = [33.33]
        horizon_list = [6.0]
        adv_clip_list = [10.0]
        weight_decay_list = [5e-4]
        warmup_frac_list = [0.05, 0.1, 0.2]
        entropy_tau_list = [1e-3]
        label_smooth_list = [0.05]

        grid = list(itertools.product(
            lr_list,
            alpha_list,
            lambda_end_list,
            gate_scale_list,
            hidden_list,
            layers_list,
            dropout_list,
            vlim_list,
            horizon_list,
            adv_clip_list,
            weight_decay_list,
            warmup_frac_list,
            entropy_tau_list,
            label_smooth_list
        ))

        results = []
        total = len(grid)

        for i, (lr, alpha_o, lambda_end, gate_scale, hidden, layers, dropout,
                v_lim, horizon, adv_clip, weight_decay, warmup_frac,
                entropy_tau, label_smooth) in enumerate(grid, 1):

            ns = argparse.Namespace(**{
                'csv': args.csv,
                'epochs': args.epochs,
                'val_ratio': args.val_ratio,
                'seed': args.seed,
                'batch_size': args.batch_size,
                'val_batch_size': args.val_batch_size,
                'lr': lr,
                'min_lr': args.min_lr,
                'warmup_frac': warmup_frac,
                'weight_decay': weight_decay,
                'alpha_o': alpha_o,
                'entropy_tau': entropy_tau,
                'label_smooth': label_smooth,
                'grad_clip': args.grad_clip,
                'hidden': hidden,
                'layers': layers,
                'dropout': dropout,
                'gate_scale': gate_scale,
                'qre_iters': args.qre_iters,
                'adv_clip': adv_clip,
                'lambda_start': args.lambda_start,
                'lambda_end': lambda_end,
                'v_lim': v_lim,
                'horizon': horizon
            })

            set_seed(ns.seed)
            print(f"[{i}/{total}] "
                  f"lr={lr} a_o={alpha_o} lam_end={lambda_end} "
                  f"g={gate_scale} h={hidden} L={layers} do={dropout} "
                  f"vlim={v_lim} H={horizon} adv_clip={adv_clip} "
                  f"wd={weight_decay} warmup={warmup_frac} "
                  f"tau={entropy_tau} ls={label_smooth}")

            ds_all = LCEpisodeDataset(ns.csv, normalize=True)
            mu_std = (ds_all.mu, ds_all.std) if ds_all.mu is not None else None
            idx_tr, idx_va = split_indices(len(ds_all), val_ratio=ns.val_ratio, seed=ns.seed)
            subset_tr = torch.utils.data.Subset(
                LCEpisodeDataset(ns.csv, normalize=True, stats=mu_std), idx_tr
            )
            subset_va = torch.utils.data.Subset(
                LCEpisodeDataset(ns.csv, normalize=True, stats=mu_std), idx_va
            )

            model = LaneChangeGameDelta(
                enc_hidden=ns.hidden,
                enc_layers=ns.layers,
                enc_dropout=ns.dropout,
                gate_scale=ns.gate_scale,
                qre_iters=ns.qre_iters,
                adv_clip=ns.adv_clip,
                v_lim=ns.v_lim,
                horizon=ns.horizon
            )

            train_loop(
                model,
                subset_tr,
                subset_va,
                epochs=ns.epochs,
                lr=ns.lr,
                min_lr=ns.min_lr,
                warmup_frac=ns.warmup_frac,
                wd=ns.weight_decay,
                alpha_o=ns.alpha_o,
                tau=ns.entropy_tau,
                label_smoothing=ns.label_smooth,
                grad_clip=args.grad_clip,
                lambda_start=ns.lambda_start,
                lambda_end=ns.lambda_end,
                batch_size=ns.batch_size,
                val_batch_size=ns.val_batch_size
            )

            dl_all = torch.utils.data.DataLoader(
                torch.utils.data.Subset(
                    LCEpisodeDataset(ns.csv, normalize=True, stats=mu_std),
                    np.arange(len(ds_all))
                ),
                batch_size=ns.val_batch_size,
                shuffle=False
            )
            metrics = eval_loop(model, dl_all)
            line = (f"ALL | e_BCE={metrics['bce_e']:.4f} acc_e={metrics['acc_e']:.3f} | "
                    f"o_BCE={metrics['bce_o']:.4f} acc_o={metrics['acc_o']:.3f} | "
                    f"avg_p={metrics['avg_p']:.3f} avg_q={metrics['avg_q']:.3f}")
            print(line)

            results.append({
                'lr': lr,
                'alpha_o': alpha_o,
                'lambda_end': lambda_end,
                'gate_scale': gate_scale,
                'hidden': hidden,
                'layers': layers,
                'dropout': dropout,
                'v_lim': v_lim,
                'horizon': horizon,
                'adv_clip': adv_clip,
                'weight_decay': weight_decay,
                'warmup_frac': warmup_frac,
                'entropy_tau': entropy_tau,
                'label_smooth': label_smooth,
                'metrics': metrics,
                'line': line
            })

        results_sorted = sorted(
            results,
            key=lambda r: (r['metrics']['bce_e'], -r['metrics']['acc_e'])
        )
        print("\n===== Leaderboard (sorted by e_BCE asc, acc_e desc) =====")
        for j, r in enumerate(results_sorted[:20], 1):
            cfg = (f"lr={r['lr']} a_o={r['alpha_o']} lam_end={r['lambda_end']} "
                   f"g={r['gate_scale']} h={r['hidden']} L={r['layers']} do={r['dropout']} "
                   f"vlim={r['v_lim']} H={r['horizon']} adv_clip={r['adv_clip']} "
                   f"wd={r['weight_decay']} warmup={r['warmup_frac']} "
                   f"tau={r['entropy_tau']} ls={r['label_smooth']}")
            print(f"#{j} {cfg} :: {r['line']}")
