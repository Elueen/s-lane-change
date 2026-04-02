import torch
from torch.optim import Optimizer


class SAM(Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        if isinstance(params, (list, tuple)):
            params = [{'params': params}]
        self.base_optimizer = base_optimizer(params, **kwargs)
        self.rho = rho
        self.adaptive = adaptive
        self.param_groups = self.base_optimizer.param_groups

        self.sam_state = {}  # key: param, value: {'e_w': ...}

    @torch.no_grad()
    def first_step(self, zero_grad: bool = True):
        grad_norm = self._grad_norm()
        scale = self.rho / (grad_norm + 1e-12)

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                if self.adaptive:
                    e_w = (p.grad * p.abs()) * scale
                else:
                    e_w = p.grad * scale

                # w <- w + e_w
                p.add_(e_w)

                if p not in self.sam_state:
                    self.sam_state[p] = {}
                self.sam_state[p]['e_w'] = e_w

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = True):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                e_w = self.sam_state.get(p, {}).get('e_w', None)
                if e_w is not None:
                    p.sub_(e_w)  # w <- w - e_w

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    def zero_grad(self):
        self.base_optimizer.zero_grad()

    def step(self):
        raise NotImplementedError

    def _grad_norm(self):
        device = self.param_groups[0]['params'][0].device
        norms = []
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if self.adaptive:
                    norms.append(((p.grad * p).norm(p=2)).to(device))
                else:
                    norms.append((p.grad.norm(p=2)).to(device))
        if len(norms) == 0:
            return torch.tensor(0., device=device)
        return torch.norm(torch.stack(norms), p=2)
