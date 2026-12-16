"""Single-process FP32 master optimization and atomic training checkpoints."""

import json
from pathlib import Path

import torch

from ..io import write_json


class BF16Optimizer:
    def __init__(self, model, lr, weight_decay=0., max_grad_norm=1.):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        self.fp32_params = [p.detach().clone().float().requires_grad_(True) for p in self.model_params]
        self.optimizer = torch.optim.AdamW(self.fp32_params, lr=lr, weight_decay=weight_decay, betas=(.9, .95))
        self.max_grad_norm = max_grad_norm
        self.scheduler = None

    def step(self):
        gradients = [p.grad.detach().float().square().sum() for p in self.model_params if p.grad is not None]
        if not gradients:
            raise ValueError('No draft gradients to optimize')
        norm = torch.stack(gradients).sum().sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite draft gradient')
        coefficient = (self.max_grad_norm/(norm+1e-6)).clamp(max=1.)
        with torch.no_grad():
            for p, master in zip(self.model_params, self.fp32_params):
                master.grad = p.grad.detach().float()*coefficient if p.grad is not None else None
        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.scheduler is not None:
            self.scheduler.step()
        with torch.no_grad():
            for p, master in zip(self.model_params, self.fp32_params):
                p.copy_(master)
                p.grad = None
        return norm.detach()

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def state_dict(self):
        return dict(optimizer=self.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict() if self.scheduler is not None else None,
                    masters=[p.detach().cpu() for p in self.fp32_params])

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state['optimizer'])
        if self.scheduler is not None and state['scheduler'] is not None:
            self.scheduler.load_state_dict(state['scheduler'])
        with torch.no_grad():
            for master, saved in zip(self.fp32_params, state['masters'], strict=True):
                master.copy_(saved)


class CheckpointManager:
    def __init__(self, directory, *, max_checkpoints, best_metric):
        if max_checkpoints < 1:
            raise ValueError('max_checkpoints must be at least 1')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.best_metric = best_metric
        self.best_step, self.best_score = None, float('-inf')
        path = self.directory/'best.json'
        if path.exists():
            best = json.loads(path.read_text())
            self.best_step, self.best_score = best['step'], best['score']

    def latest_path(self):
        files = sorted(self.directory.glob('step-*.pt'))
        return files[-1] if files else None

    def save(self, state, step):
        path = self.directory/f'step-{step:09d}.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(path)
        for old in sorted(self.directory.glob('step-*.pt'))[:-self.max_checkpoints]:
            old.unlink()

    def load(self):
        return torch.load(self.latest_path(), map_location='cpu', weights_only=False)

    def is_better(self, result):
        return result[self.best_metric] > self.best_score

    def update_best(self, step, result):
        self.best_step, self.best_score = step, result[self.best_metric]
        write_json(self.directory/'best.json', dict(step=step, score=self.best_score, metric=self.best_metric))
