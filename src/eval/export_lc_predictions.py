import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from test_LC_game_5 import LCEpisodeDataset, split_indices, LaneChangeGameDelta, to_device, set_seed, MLPEncoder

class LaneChangeMLP(nn.Module):
    def __init__(self, enc_hidden=64, enc_layers=2, enc_dropout=0.0):
        super().__init__()
        self.encoder = MLPEncoder(in_dim=14, out_dim=enc_hidden, hidden=enc_hidden, layers=enc_layers, dropout=enc_dropout)
        self.head_e = nn.Linear(enc_hidden, 1)
        self.head_o = nn.Linear(enc_hidden, 1)

    def forward(self, X_norm, X_raw):
        h = self.encoder(X_norm)
        p = torch.sigmoid(self.head_e(h).squeeze(-1))
        q = torch.sigmoid(self.head_o(h).squeeze(-1))
        return {"p": p, "q": q}

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="data/episodes_1.csv")
parser.add_argument("--ckpt", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--model_type", type=str, default="game", choices=["game", "mlp"])
parser.add_argument("--val_ratio", type=float, default=0.2)
parser.add_argument("--split", type=str, default="val", choices=["all", "train", "val"])
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--gate_scale", type=float, default=0.7)
parser.add_argument("--qre_iters", type=int, default=40)
parser.add_argument("--adv_clip", type=float, default=5.0)
parser.add_argument("--v_lim", type=float, default=33.33)
parser.add_argument("--horizon", type=float, default=6.0)
args = parser.parse_args()

set_seed(args.seed)

base_dir = os.path.dirname(args.csv) if os.path.dirname(args.csv) != "" else "."
ds_list = []
mu_std = None
for i in range(1, 61):
    csv_i = os.path.join(base_dir, f"episodes_{i}.csv")
    if not os.path.exists(csv_i):
        continue
    ds_i = LCEpisodeDataset(csv_i, normalize=True, stats=mu_std)
    if mu_std is None:
        mu_std = (ds_i.mu, ds_i.std) if ds_i.mu is not None else None
    ds_list.append(ds_i)
if len(ds_list) == 0:
    raise RuntimeError(f"No episodes_*.csv found under {base_dir}")
ds_all = torch.utils.data.ConcatDataset(ds_list)
idx_tr, idx_va = split_indices(len(ds_all), val_ratio=args.val_ratio, seed=args.seed)
if args.split == "all":
    ds_eval = ds_all
elif args.split == "train":
    ds_eval = torch.utils.data.Subset(ds_all, idx_tr)
else:
    ds_eval = torch.utils.data.Subset(ds_all, idx_va)

dl = torch.utils.data.DataLoader(ds_eval, batch_size=args.batch_size, shuffle=False)

if args.model_type == "game":
    model = LaneChangeGameDelta(
        enc_hidden=args.hidden,
        enc_layers=args.layers,
        enc_dropout=args.dropout,
        gate_scale=args.gate_scale,
        qre_iters=args.qre_iters,
        adv_clip=args.adv_clip,
        v_lim=args.v_lim,
        horizon=args.horizon,
    )
else:
    model = LaneChangeMLP(enc_hidden=args.hidden, enc_layers=args.layers, enc_dropout=args.dropout)

model = to_device(model)
state = torch.load(args.ckpt)
# state = torch.load(args.ckpt, map_location="cpu")
model.load_state_dict(state)
model.eval()

all_rows = []
sample_offset = 0
with torch.no_grad():
    for Xn, Xr, y_e, y_o, w in dl:
        Xn = to_device(Xn)
        Xr = to_device(Xr)
        y_e = to_device(y_e)
        y_o = to_device(y_o)
        out = model(Xn, Xr)
        p = out["p"]
        q = out["q"]
        v_e = Xr[:, 0]
        ttc_c = Xr[:, 2]
        dhw_c = Xr[:, 3]
        ttc_r = Xr[:, 8]
        dhw_r = Xr[:, 9]
        if args.model_type == "game":
            A = out["A"]
            B = out["B"]
            Ue_C = q * A[:, 1, 1] + (1.0 - q) * A[:, 1, 0]
            Ue_S = q * A[:, 0, 1] + (1.0 - q) * A[:, 0, 0]
            dUe = Ue_C - Ue_S
            Uo_Y = p * B[:, 1, 1] + (1.0 - p) * B[:, 0, 1]
            Uo_N = p * B[:, 1, 0] + (1.0 - p) * B[:, 0, 0]
            dUo = Uo_Y - Uo_N
        n = p.shape[0]
        rows = {
            "sample_id": np.arange(sample_offset, sample_offset + n, dtype=np.int64),
            "y_e": y_e.cpu().numpy(),
            "y_o": y_o.cpu().numpy(),
            "p": p.cpu().numpy(),
            "q": q.cpu().numpy(),
            "v_e": v_e.cpu().numpy(),
            "ttc_c": ttc_c.cpu().numpy(),
            "dhw_c": dhw_c.cpu().numpy(),
            "ttc_r": ttc_r.cpu().numpy(),
            "dhw_r": dhw_r.cpu().numpy(),
        }
        if args.model_type == "game":
            rows["dUe"] = dUe.cpu().numpy()
            rows["dUo"] = dUo.cpu().numpy()
        all_rows.append(rows)
        sample_offset += n

if len(all_rows) == 0:
    raise RuntimeError("No samples in eval dataset")

keys = list(all_rows[0].keys())
data = {}
for k in keys:
    data[k] = np.concatenate([r[k] for r in all_rows], axis=0)
df = pd.DataFrame(data)
os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) != "" else ".", exist_ok=True)
df.to_csv(args.out, index=False)
print(f"saved predictions to {args.out}, n={len(df)}")
