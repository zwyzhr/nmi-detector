from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class TrainingConfig:
    stage1_epochs: int = 50
    stage2_epochs: int = 30  # Implementation default.
    stage3_epochs: int = 20
    head_epochs: int = 20
    batch_size: int = 64
    horizon: int = 60
    initial_lr: float = 1e-3
    stage3_lr: float = 1e-4
    head_lr: float = 1e-3
    head_weight_decay: float = 1e-4
    noise_std: float = 0.1

    def __post_init__(self):
        for name in ("stage1_epochs", "stage2_epochs", "stage3_epochs", "head_epochs",
                     "batch_size", "horizon"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("initial_lr", "stage3_lr", "head_lr", "noise_std"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(self.head_weight_decay) or self.head_weight_decay < 0:
            raise ValueError("head_weight_decay must be finite and nonnegative")


def _epochs(count, batch_size, n_epochs, optimizer, batch_loss, order_rng):
    history = []
    for _ in range(n_epochs):
        total = 0.0
        for indices in torch.randperm(count, generator=order_rng).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(indices)
            if not torch.isfinite(loss):
                raise ValueError("non-finite nominal training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append(total / count)
    optimizer.zero_grad(set_to_none=True)
    return history


def train_model(model, prior, y, a, m, config: TrainingConfig, seed=0):
    """Fit the model and prior on one continuous, training-standardized normal record."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    y = torch.as_tensor(y, device=device, dtype=dtype)
    a = torch.as_tensor(a, device=device, dtype=dtype)
    m = torch.as_tensor(m, device=device)
    if y.ndim != 2 or a.ndim != 2 or m.ndim != 1:
        raise ValueError("expected sensor [T,D], command [T,A] or [T-1,A], and mode [T]")
    if len(a) not in (len(y), len(y) - 1) or len(m) != len(y):
        raise ValueError("nominal record lengths do not align")
    if not torch.isfinite(y).all() or not torch.isfinite(a).all():
        raise ValueError("training sensors and commands must be finite")
    if m.is_floating_point() or m.is_complex() or (m < 0).any():
        raise ValueError("training modes must be nonnegative integer indices")
    m = m.long()
    W, H = model.context, config.horizon
    n_context = len(y) - W + 1
    n_forecast = n_context - H
    if n_forecast < 1 or n_context < 8:
        raise ValueError("training needs a complete context and forecast plus eight encodings for the prior")

    order_rng = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 1)
    contexts = y.unfold(0, W, 1).transpose(1, 2)
    report = {"n_contexts": n_context, "n_forecast_origins": n_forecast}

    model.eval().requires_grad_(False)
    model.encoder.train().requires_grad_(True)
    model.decoder.train().requires_grad_(True)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=config.initial_lr)

    def reconstruction(indices):
        batch = contexts[indices]
        return F.mse_loss(model.reconstruct(batch), batch)

    report["stage1"] = _epochs(n_context, config.batch_size, config.stage1_epochs,
                               optimizer, reconstruction, order_rng)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        codes = torch.cat([model.encode(batch) for batch in contexts.split(config.batch_size)])
    prior.fit(codes, seed=seed)
    prior.eval().requires_grad_(False)

    model.train().requires_grad_(True)
    for frozen in (model.encoder, model.decoder, model.mode_head):
        frozen.eval().requires_grad_(False)
    future_offsets = torch.arange(H + 1, device=device)

    def prediction(indices, noise_std):
        endpoints = (indices.to(device) + W - 1)[:, None] + future_offsets
        commands = a[endpoints[:, :-1]]
        modes = m[endpoints]
        shape = (len(indices), H, 8)
        noise = y.new_zeros(shape) if noise_std == 0 else (
            torch.randn(shape, device=device, dtype=dtype, generator=noise_rng) * noise_std)
        _, readings = model.rollout(codes[indices], commands, modes, noise)
        residual = readings[:, 1:] - y[endpoints[:, 1:]]
        return residual.square().sum(dim=(1, 2)).mean()

    dynamics = [p for p in model.parameters() if p.requires_grad]
    for stage, epochs, rate, noise_std in (
        ("stage2", config.stage2_epochs, config.initial_lr, 0.0),
        ("stage3", config.stage3_epochs, config.stage3_lr, config.noise_std),
    ):
        optimizer = torch.optim.Adam(dynamics, lr=rate)
        report[stage] = _epochs(n_forecast, config.batch_size, epochs, optimizer,
                                lambda batch: prediction(batch, noise_std), order_rng)

    model.eval().requires_grad_(False)
    model.mode_head.train().requires_grad_(True)
    optimizer = torch.optim.Adam(model.mode_head.parameters(), lr=config.head_lr,
                                 weight_decay=config.head_weight_decay)

    def head_loss(indices):
        target = model.mode_embedding(m[indices + W - 1])
        difference = model.mode_head(codes[indices]) - target
        return difference.square().sum(dim=1).mean()

    report["mode_head"] = _epochs(n_context, config.batch_size, config.head_epochs,
                                  optimizer, head_loss, order_rng)
    model.eval().requires_grad_(False)
    return report
