import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

DATA_FILE = os.path.join('data', '01_tracks.csv')
LC_SUMMARY_FILE = 'lane_change_summary.csv'
MODEL_A_FILE = 'model_A_yield_predictor.joblib'

FPS = 25
PRE_SECONDS = 1.5
POST_SECONDS = 6.0
SAFE_TIME = 2.0
MIN_LC_DURATION = 3.0
DELTA_TTC_TH = 0.5
DELTA_DHW_TH = 2.0

PRE_FRAMES = int(PRE_SECONDS * FPS)
POST_FRAMES = int(POST_SECONDS * FPS)
MIN_LC_FRAMES = int(MIN_LC_DURATION * FPS)
DT = 1.0 / FPS
EPS = 1e-3

df = pd.read_csv(DATA_FILE)
summary_df = pd.read_csv(LC_SUMMARY_FILE)
summary_df['left_ok'] = summary_df['left_exists'].notnull()
summary_df['right_ok'] = summary_df['right_exists'].notnull()
summary_df['file'] = summary_df['file'].map(lambda p: os.path.basename(p))
SUMMARY_KEY = (os.path.basename(DATA_FILE),)
summary_map = summary_df.set_index(['file', 'laneId'])[['left_ok', 'right_ok']].to_dict('index')

def rle_true_runs(mask: np.ndarray):
    if mask.ndim != 1:
        mask = mask.ravel()
    diff = np.diff(mask.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return list(zip(starts, ends))

def side_cols(side: str, name: str) -> str:
    return f'{side}{name}'

def build_pre_features(grp_pre: pd.DataFrame, side: str) -> dict:
    last = grp_pre.iloc[-1]
    ego_vx = float(last.get('xVelocity', 0.0))
    ego_vy = float(last.get('yVelocity', 0.0))
    ego_ax = float(last.get('xAcceleration', 0.0))
    ego_ay = float(last.get('yAcceleration', 0.0))
    prec_lane_v = float(last.get('precedingXVelocity', np.nan))
    fol_ttc_seq = grp_pre[side_cols(side, 'Following_TTC')].to_numpy()
    fol_dhw_seq = grp_pre[side_cols(side, 'Following_DHW')].to_numpy()
    fol_id_last = int(last.get(side_cols(side, 'FollowingId'), 0))
    fol_v_last = float(last.get(side_cols(side, 'Following_V'), np.nan))
    pre_ttc_seq = grp_pre[side_cols(side, 'Preceding_TTC')].to_numpy()
    pre_dhw_seq = grp_pre[side_cols(side, 'Preceding_DHW')].to_numpy()
    pre_id_last = int(last.get(side_cols(side, 'PrecedingId'), 0))
    pre_v_last = float(last.get(side_cols(side, 'Preceding_V'), np.nan))
    ttc_seq = grp_pre.get('ttc', pd.Series([np.nan]*len(grp_pre))).to_numpy()
    dhw_seq = grp_pre.get('dhw', pd.Series([np.nan]*len(grp_pre))).to_numpy()
    def nanmin(x):
        x = np.asarray(x); x = x[np.isfinite(x)]
        return np.min(x) if x.size > 0 else np.nan
    return dict(
        ego_vx=ego_vx, ego_vy=ego_vy, ego_ax=ego_ax, ego_ay=ego_ay,
        side_is_left=1 if side == 'left' else 0,
        has_follower=1 if fol_id_last != 0 else 0,
        has_preceding=1 if pre_id_last != 0 else 0,
        fol_ttc_min=nanmin(fol_ttc_seq),
        fol_ttc_last=float(fol_ttc_seq[-1]) if np.isfinite(fol_ttc_seq[-1]) else np.nan,
        fol_dhw_last=float(fol_dhw_seq[-1]) if np.isfinite(fol_dhw_seq[-1]) else np.nan,
        fol_rel_vx=(fol_v_last - ego_vx) if np.isfinite(fol_v_last) else np.nan,
        pre_ttc_min=nanmin(pre_ttc_seq),
        pre_ttc_last=float(pre_ttc_seq[-1]) if np.isfinite(pre_ttc_seq[-1]) else np.nan,
        pre_dhw_last=float(pre_dhw_seq[-1]) if np.isfinite(pre_dhw_seq[-1]) else np.nan,
        pre_more_flow=1 if (np.isfinite(pre_v_last) and np.isfinite(prec_lane_v) and (pre_v_last > prec_lane_v)) else 0,
        ttc_min=nanmin(ttc_seq),
        dhw_min=nanmin(dhw_seq),
    )

def detect_lane_change(grp_post: pd.DataFrame, original_lane, min_frames: int) -> bool:
    lane_mask = (grp_post['laneId'].to_numpy() != original_lane)
    if lane_mask.sum() < min_frames:
        return False
    runs = rle_true_runs(lane_mask)
    return any((e - s + 1) >= min_frames for s, e in runs)

def is_yield(grp_post: pd.DataFrame, side: str, delta_ttc_th: float = DELTA_TTC_TH, delta_dhw_th: float = DELTA_DHW_TH) -> bool:
    fol_ttc = grp_post[side_cols(side, 'Following_TTC')].to_numpy()
    fol_dhw = grp_post[side_cols(side, 'Following_DHW')].to_numpy()
    if len(fol_ttc) == 0 or len(fol_dhw) == 0:
        return False
    ts, te = 0, len(fol_ttc) - 1
    def valid_delta(x):
        xv = np.asarray(x, dtype=float)
        if not np.isfinite(xv[ts]) or not np.isfinite(xv[te]):
            return -np.inf
        return float(xv[te] - xv[ts])
    d_ttc = valid_delta(fol_ttc)
    d_dhw = valid_delta(fol_dhw)
    return (d_ttc > delta_ttc_th) or (d_dhw > delta_dhw_th)

def util_from_window(pre_clip: pd.DataFrame, post_clip: pd.DataFrame, side: str):
    def tanh_map(x):
        if not np.isfinite(x):
            return 0.0
        return float(np.tanh(x/2.0))
    ttc_post = post_clip.get('ttc', pd.Series([np.nan]*len(post_clip))).to_numpy()
    u_ego_s = tanh_map(np.nanmin(ttc_post[np.isfinite(ttc_post)]) if np.any(np.isfinite(ttc_post)) else np.nan)
    sp = lambda g: np.hypot(g.get('xVelocity', pd.Series(0)).to_numpy(), g.get('yVelocity', pd.Series(0)).to_numpy())
    speed_pre = np.nanmean(sp(pre_clip))
    speed_post = np.nanmean(sp(post_clip))
    u_ego_e = float(speed_post - speed_pre)
    acc_mag = np.hypot(post_clip.get('xAcceleration', pd.Series(0)).to_numpy(), post_clip.get('yAcceleration', pd.Series(0)).to_numpy())
    jerk = np.diff(acc_mag, prepend=acc_mag[:1]) / DT
    u_ego_c = -float(np.nanmean(np.abs(acc_mag)) + np.nanmean(np.abs(jerk)))
    fol_ttc_post = post_clip.get(side_cols(side,'Following_TTC'), pd.Series([np.nan]*len(post_clip))).to_numpy()
    u_fol_s = tanh_map(np.nanmin(fol_ttc_post[np.isfinite(fol_ttc_post)]) if np.any(np.isfinite(fol_ttc_post)) else np.nan)
    fol_v_pre = pre_clip.get(side_cols(side,'Following_V'), pd.Series([np.nan]*len(pre_clip))).to_numpy()
    fol_v_post = post_clip.get(side_cols(side,'Following_V'), pd.Series([np.nan]*len(post_clip))).to_numpy()
    u_fol_e = float(np.nanmean(fol_v_post) - np.nanmean(fol_v_pre))
    fol_a_post = np.diff(fol_v_post, prepend=fol_v_post[:1]) / DT
    fol_jerk_post = np.diff(fol_a_post, prepend=fol_a_post[:1]) / DT
    u_fol_c = -float(np.nanmean(np.abs(fol_a_post)) + np.nanmean(np.abs(fol_jerk_post)))
    return u_ego_s, u_ego_e, u_ego_c, u_fol_s, u_fol_e, u_fol_c

records = []
for vid, group in df.groupby('id'):
    grp = group.sort_values('frame').reset_index(drop=True)
    if grp.empty:
        continue
    original_lane = grp['laneId'].iat[0]
    lane_key = SUMMARY_KEY + (original_lane,)
    m = summary_map.get(lane_key, {})
    sides = [s for s in ('left', 'right') if m.get(f'{s}_ok', False)]
    if not sides:
        continue
    prec_vel = grp['precedingXVelocity'].to_numpy()
    for side in sides:
        pre_v  = grp.get(side_cols(side, 'Preceding_V'), pd.Series(np.nan, index=grp.index)).to_numpy()
        pre_ttc= grp.get(side_cols(side, 'Preceding_TTC'), pd.Series(np.nan, index=grp.index)).to_numpy()
        pre_id = grp.get(side_cols(side, 'PrecedingId'), pd.Series(0, index=grp.index)).to_numpy()
        no_pre = (pre_id == 0)
        valid_pre = (~no_pre) & (pre_ttc >= SAFE_TIME)
        more_flow = (pre_v > prec_vel)
        c1 = (no_pre | (valid_pre & more_flow))
        if not c1.any():
            continue
        runs = rle_true_runs(c1)
        valid_runs = [(s_idx, e_idx) for (s_idx, e_idx) in runs if (e_idx - s_idx + 1) >= PRE_FRAMES]
        if not valid_runs:
            continue
        for (s_idx, e_idx) in valid_runs:
            t0 = s_idx + PRE_FRAMES - 1
            post_start = t0 + 1
            post_end = t0 + POST_FRAMES
            if post_end >= len(grp):
                continue
            pre_clip = grp.iloc[s_idx: t0 + 1]
            post_clip = grp.iloc[post_start: post_end + 1]
            feat = build_pre_features(pre_clip, side)
            feat.update(dict(id=int(vid), t0_frame=int(grp.iloc[t0]['frame']), side=side))
            a_e_change = int(detect_lane_change(post_clip, original_lane, MIN_LC_FRAMES))
            a_f_yield  = int(is_yield(post_clip, side))
            u = util_from_window(pre_clip, post_clip, side)
            feat.update(dict(a_e=a_e_change, a_f=a_f_yield,
                             u_ego_s=u[0], u_ego_e=u[1], u_ego_c=u[2],
                             u_fol_s=u[3], u_fol_e=u[4], u_fol_c=u[5]))
            records.append(feat)

events = pd.DataFrame.from_records(records)

modelA_pack = joblib.load(MODEL_A_FILE)
modelA = modelA_pack['model']
featA = modelA_pack['features']

for c in featA:
    if c not in events.columns:
        events[c] = 0.0
XA = events[featA].replace([np.inf,-np.inf], np.nan).fillna(0.0)
p_yield = modelA.predict_proba(XA)[:,1]
p_obs = np.where(events['a_f'].values.astype(int)==1, p_yield, 1.0 - p_yield)
w_ips = 1.0 / np.clip(p_obs, EPS, 1.0)
events['w_ips'] = w_ips

util_cols = ['u_ego_s','u_ego_e','u_ego_c','u_fol_s','u_fol_e','u_fol_c']
for c in util_cols:
    events[c] = events[c].replace([np.inf,-np.inf], np.nan)

groups = events['id'].astype(int).values
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(splitter.split(events, groups=groups))
tr = events.iloc[train_idx].reset_index(drop=True)
va = events.iloc[val_idx].reset_index(drop=True)

def robust_scale_fit(y):
    q05 = np.nanpercentile(y, 5)
    q95 = np.nanpercentile(y, 95)
    if not np.isfinite(q05): q05 = np.nanmin(y)
    if not np.isfinite(q95): q95 = np.nanmax(y)
    if q95 - q05 < 1e-8:
        q95 = q05 + 1.0
    return float(q05), float(q95)

def robust_scale_apply(y, a, b):
    z = (y - a) / (b - a)
    return np.clip(z, 0.0, 1.0)

scales = {}
for c in util_cols:
    a, b = robust_scale_fit(tr[c].astype(float).values)
    scales[c] = (a,b)
    tr[c+'_n'] = robust_scale_apply(tr[c].astype(float).values, a, b)
    va[c+'_n'] = robust_scale_apply(va[c].astype(float).values, a, b)

feature_cols_B = [
    'ego_vx','ego_vy','ego_ax','ego_ay',
    'side_is_left','has_follower','has_preceding',
    'fol_ttc_min','fol_ttc_last','fol_dhw_last','fol_rel_vx',
    'pre_ttc_min','pre_ttc_last','pre_dhw_last','pre_more_flow',
    'ttc_min','dhw_min',
    'a_e'
]
for c in feature_cols_B:
    if c not in tr.columns:
        tr[c] = 0.0
        va[c] = 0.0

Xtr = tr[feature_cols_B].replace([np.inf,-np.inf], np.nan).fillna(0.0).values.astype(np.float32)
Xva = va[feature_cols_B].replace([np.inf,-np.inf], np.nan).fillna(0.0).values.astype(np.float32)
Ytr = tr[[c+'_n' for c in util_cols]].values.astype(np.float32)
Yva = va[[c+'_n' for c in util_cols]].values.astype(np.float32)
Wtr = tr['w_ips'].values.astype(np.float32)
Wva = va['w_ips'].values.astype(np.float32)

def head_index(ae, af):
    return ae*2 + af if ae in (0,1) and af in (0,1) else 0

Htr = np.array([head_index(ae, af) for ae,af in zip(tr['a_e'].astype(int).values, tr['a_f'].astype(int).values)], dtype=np.int64)
Hva = np.array([head_index(ae, af) for ae,af in zip(va['a_e'].astype(int).values, va['a_f'].astype(int).values)], dtype=np.int64)

class MHNet(nn.Module):
    def __init__(self, in_dim, hid=128, out_dim=6, heads=4):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hid, out_dim) for _ in range(heads)])
    def forward(self, x):
        z = self.trunk(x)
        return [h(z) for h in self.heads]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = MHNet(in_dim=Xtr.shape[1]).to(device)
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
loss_fn = nn.HuberLoss(delta=1.0, reduction='none')

def batch_iter(X, Y, H, W, bs=256, shuffle=True):
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, n, bs):
        j = idx[i:i+bs]
        yield X[j], Y[j], H[j], W[j]

best_va = np.inf
pat = 12
bad = 0
for epoch in range(200):
    net.train()
    tr_loss = 0.0
    for xb, yb, hb, wb in batch_iter(Xtr, Ytr, Htr, Wtr, bs=256, shuffle=True):
        xb_t = torch.from_numpy(xb).to(device)
        yb_t = torch.from_numpy(yb).to(device)
        hb_t = torch.from_numpy(hb).to(device)
        wb_t = torch.from_numpy(wb).to(device)
        preds = net(xb_t)
        sel = torch.gather(torch.stack(preds, dim=1), 1, hb_t.view(-1,1,1).expand(-1,1,6)).squeeze(1)
        l = loss_fn(sel, yb_t).mean(dim=1)
        l = (l * wb_t).mean()
        opt.zero_grad(); l.backward(); opt.step()
        tr_loss += l.item()
    net.eval()
    with torch.no_grad():
        xb = torch.from_numpy(Xva).to(device)
        yb = torch.from_numpy(Yva).to(device)
        hb = torch.from_numpy(Hva).to(device)
        wb = torch.from_numpy(Wva).to(device)
        preds = net(xb)
        sel = torch.gather(torch.stack(preds, dim=1), 1, hb.view(-1,1,1).expand(-1,1,6)).squeeze(1)
        lva = loss_fn(sel, yb).mean(dim=1)
        lva = (lva * wb).mean().item()
    if lva + 1e-6 < best_va:
        best_va = lva
        bad = 0
        best_state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= pat:
            break

if 'best_state' in locals():
    net.load_state_dict(best_state)

save_pack = {
    'state_dict': net.state_dict(),
    'feature_cols_B': feature_cols_B,
    'util_cols': util_cols,
    'scales': scales,
    'modelA_file': MODEL_A_FILE,
    'fps': FPS,
}
torch.save(save_pack, 'model_B_utility_regressor.pt')
print('saved model_B_utility_regressor.pt')

def predict_expected_ego_utility(sample_df):
    packA = joblib.load(MODEL_A_FILE)
    modA = packA['model']; featA = packA['features']
    packB = torch.load('model_B_utility_regressor.pt', map_location='cpu')
    netB = MHNet(in_dim=len(packB['feature_cols_B']))
    netB.load_state_dict(packB['state_dict']); netB.eval()
    xa = sample_df[featA].replace([np.inf,-np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    xb = sample_df[packB['feature_cols_B']].replace([np.inf,-np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    with torch.no_grad():
        p_y = modA.predict_proba(xa)[:,1]
        preds = netB(torch.from_numpy(xb))
        preds = [p.numpy() for p in preds]
    s = packB['scales']
    def inv(norm, key):
        a,b = s[key]
        return norm * (b - a) + a
    out = []
    for i in range(xb.shape[0]):
        ue_cy = inv(preds[3][i,0], 'u_ego_s'), inv(preds[3][i,1], 'u_ego_e'), inv(preds[3][i,2], 'u_ego_c')
        ue_cb = inv(preds[2][i,0], 'u_ego_s'), inv(preds[2][i,1], 'u_ego_e'), inv(preds[2][i,2], 'u_ego_c')
        ue_sy = inv(preds[1][i,0], 'u_ego_s'), inv(preds[1][i,1], 'u_ego_e'), inv(preds[1][i,2], 'u_ego_c')
        ue_sb = inv(preds[0][i,0], 'u_ego_s'), inv(preds[0][i,1], 'u_ego_e'), inv(preds[0][i,2], 'u_ego_c')
        eu_change = p_y[i]*sum(ue_cy) + (1.0-p_y[i])*sum(ue_cb)
        eu_stay = p_y[i]*sum(ue_sy) + (1.0-p_y[i])*sum(ue_sb)
        out.append({'EU_change': eu_change, 'EU_stay': eu_stay})
    return pd.DataFrame(out)

print('done')
