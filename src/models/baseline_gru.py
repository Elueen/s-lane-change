import os
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split


class SeqDataset(Dataset):
    def __init__(self, obs, act):
        self.obs = torch.from_numpy(obs).float()
        self.act = torch.from_numpy(act).long()

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        return self.obs[idx], self.act[idx]


class GRUBCPolicy(nn.Module):
    def __init__(self, obs_dim, hidden_dim, num_layers, num_actions, dropout):
        super().__init__()
        self.gru = nn.GRU(input_size=obs_dim,
                          hidden_size=hidden_dim,
                          num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_actions)
        )

    def forward(self, x, h0=None):
        out, h = self.gru(x, h0)
        logits = self.head(out)
        return logits, h


def load_npz_dataset(path):
    data = np.load(path)
    if "obs_train" in data:
        obs_train = data["obs_train"]
        act_train = data["act_train"]
        obs_val = data["obs_val"]
        act_val = data["act_val"]
        train_ds = SeqDataset(obs_train, act_train)
        val_ds = SeqDataset(obs_val, act_val)
    else:
        obs = data["obs"]
        act = data["act"]
        ds = SeqDataset(obs, act)
        n = len(ds)
        n_val = max(1, int(0.1 * n))
        n_train = n - n_val
        train_ds, val_ds = random_split(ds, [n_train, n_val])
    return train_ds, val_ds


def train_epoch(model, loader, device, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for obs, act in loader:
        obs = obs.to(device)
        act = act.to(device)
        logits, _ = model(obs)
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        targets = act.view(B * T)
        mask = targets >= 0
        if mask.sum() == 0:
            continue
        logits = logits[mask]
        targets = targets[mask]
        loss = criterion(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item() * mask.sum().item()
        preds = logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_count += mask.sum().item()
    if total_count == 0:
        return 0.0, 0.0
    return total_loss / total_count, total_correct / total_count


def eval_epoch(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for obs, act in loader:
            obs = obs.to(device)
            act = act.to(device)
            logits, _ = model(obs)
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = act.view(B * T)
            mask = targets >= 0
            if mask.sum() == 0:
                continue
            logits = logits[mask]
            targets = targets[mask]
            loss = criterion(logits, targets)
            total_loss += loss.item() * mask.sum().item()
            preds = logits.argmax(dim=-1)
            total_correct += (preds == targets).sum().item()
            total_count += mask.sum().item()
    if total_count == 0:
        return 0.0, 0.0
    return total_loss / total_count, total_correct / total_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", required=True)
    ap.add_argument("--out_dir", default="gru_bc_ckpts")
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=1)
    ap.add_argument("--num_actions", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train_ds, val_ds = load_npz_dataset(args.data_npz)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, drop_last=False)

    sample_obs, _ = next(iter(train_loader))
    obs_dim = sample_obs.shape[-1]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = GRUBCPolicy(obs_dim=obs_dim,
                        hidden_dim=args.hidden_dim,
                        num_layers=args.num_layers,
                        num_actions=args.num_actions,
                        dropout=args.dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr,
                                  weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_path = os.path.join(args.out_dir, "gru_bc_best.pth")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, device, optimizer, criterion)
        val_loss, val_acc = eval_epoch(model, val_loader, device, criterion)
        print(f"epoch {epoch:03d} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        torch.save({"epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_acc": val_acc},
                   os.path.join(args.out_dir, f"gru_bc_epoch{epoch:03d}.pth"))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"epoch": epoch,
                        "model_state": model.state_dict(),
                        "val_acc": val_acc},
                       best_path)
            print(f"updated best model, val_acc={val_acc:.4f}")

    print("best_val_acc:", best_val_acc)
    print("best_model_path:", best_path)


if __name__ == "__main__":
    main()
