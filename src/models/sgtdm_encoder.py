import torch
import torch.nn as nn
import torch.nn.functional as F


def supervised_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    device = z.device
    B = z.size(0)
    z = F.normalize(z, dim=1)
    sim = torch.matmul(z, z.t()) / temperature
    logits_mask = torch.ones((B, B), device=device) - torch.eye(B, device=device)
    sim = sim * logits_mask

    labels = labels.view(-1, 1)
    pos_mask = torch.eq(labels, labels.t()).float().to(device) * logits_mask

    sim_max, _ = torch.max(sim, dim=1, keepdim=True)
    sim = sim - sim_max.detach()

    exp_sim = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

    pos_count = pos_mask.sum(dim=1)
    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / (pos_count + 1e-12)

    loss = -mean_log_prob_pos
    valid = (pos_count > 0).float()
    loss = (loss * valid).sum() / (valid.sum() + 1e-12)
    return loss


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GRUEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 1, bidir: bool = True):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidir,
        )
        self.out_dim = hidden * (2 if bidir else 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return out[:, -1, :]


class ExplicitOnlyModel(nn.Module):
    def __init__(self, u_dim: int, emb_dim: int = 64, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = MLP(u_dim, hidden=hidden, out_dim=emb_dim, dropout=dropout)

    def forward(self, X: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.proj(u)


class ImplicitOnlyModel(nn.Module):
    def __init__(self, x_dim: int, emb_dim: int = 64, enc_hidden: int = 128, proj_hidden: int = 128, bidir: bool = True, dropout: float = 0.1):
        super().__init__()
        self.enc = GRUEncoder(x_dim, hidden=enc_hidden, bidir=bidir)
        self.proj = MLP(self.enc.out_dim, hidden=proj_hidden, out_dim=emb_dim, dropout=dropout)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = self.enc(X)
        return self.proj(h)


class ImplicitAuxModel(nn.Module):
    def __init__(self, x_dim: int, aux_dim: int, emb_dim: int = 64, enc_hidden: int = 128, proj_hidden: int = 128, aux_hidden: int = 128, bidir: bool = True, dropout: float = 0.1):
        super().__init__()
        self.enc = GRUEncoder(x_dim, hidden=enc_hidden, bidir=bidir)
        self.proj = MLP(self.enc.out_dim, hidden=proj_hidden, out_dim=emb_dim, dropout=dropout)
        self.aux = MLP(self.enc.out_dim, hidden=aux_hidden, out_dim=aux_dim, dropout=dropout)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(X)
        z = self.proj(h)
        aux_hat = self.aux(h)
        return z, aux_hat


class HybridModel(nn.Module):
    def __init__(self, x_dim: int, u_dim: int, emb_dim: int = 64, enc_hidden: int = 128, proj_hidden: int = 192, bidir: bool = True, dropout: float = 0.1):
        super().__init__()
        self.enc = GRUEncoder(x_dim, hidden=enc_hidden, bidir=bidir)
        self.proj = MLP(self.enc.out_dim + u_dim, hidden=proj_hidden, out_dim=emb_dim, dropout=dropout)

    def forward(self, X: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        h = self.enc(X)
        hu = torch.cat([h, u], dim=1)
        return self.proj(hu)
