# train_LC_game_fixed.py
import os
import argparse
import torch
import torch.nn as nn

from test_LC_game_5 import (
    LCEpisodeDataset,
    PayoffBuilderDelta,
    QRELayer,
    train_loop,
    split_indices,
    set_seed,
    to_device,
)

class LaneChangeGameFixed(nn.Module):
    """
    固定权重博弈 baseline：
    - 不使用 gating（没有根据上下文的权重调节）
    - 仍然使用 PayoffBuilderDelta 学习全局的 S/E/C/R 权重和安全映射
    - 仍然用 QRELayer 求解 (p, q)
    """
    def __init__(self, qre_iters=40, adv_clip=5.0, v_lim=None, horizon=6.0):
        super().__init__()
        # gate_scale 可以设成 0.0，但我们直接在 forward 里传 gates=None，
        # 这样 PayoffBuilderDelta 只用全局 w_e_logits / w_o_logits
        self.payoff = PayoffBuilderDelta(gate_scale=0.0, v_lim=v_lim, horizon=horizon)
        self.qre = QRELayer(iters=qre_iters, adv_clip=adv_clip)

    def forward(self, X_norm, X_raw):
        # 固定权重 ⇒ gating 关闭 ⇒ gates=None
        A, B = self.payoff(X_raw, gates=None)
        p, q, joint = self.qre(A, B)
        return {
            "p": p,       # ego LC 概率
            "q": q,       # opponent yield 概率
            "joint": joint,
            "A": A,
            "B": B,
        }


def main():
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

    print("Num samples:", len(ds_all), "| Train:", len(subset_tr), "Val:", len(subset_va))

    model = LaneChangeGameFixed(
        qre_iters=args.qre_iters,
        adv_clip=args.adv_clip,
        v_lim=args.v_lim,
        horizon=args.horizon,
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
    save_path = "models/lc_fixed_NG.pth"
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] Fixed-weight game model saved to {save_path}")


if __name__ == "__main__":
    main()
