from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class SearchConfig:
    horizons: tuple[int, ...] = (5, 15, 60)
    steps: int = 30
    restarts: int = 4
    step_size: float = 0.05
    init_variance: float = 1e-3
    lambda_n: float = 0.10
    lambda_w: float = 1.0
    alpha: float = 0.01
    zeta: float = 0.05
    lambda_cm: float = 0.05
    tail_value: float = 0.0

    def __post_init__(self):
        horizons = tuple(self.horizons)
        if not horizons or any(type(h) is not int or h <= 0 for h in horizons):
            raise ValueError("horizons must be positive integers")
        if len(set(horizons)) != len(horizons):
            raise ValueError("each horizon must appear once")
        object.__setattr__(self, "horizons", horizons)
        if any(type(v) is not int or v < 1 for v in (self.steps, self.restarts)):
            raise ValueError("steps and restarts must be positive integers")
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        weights = (self.init_variance, self.lambda_n, self.lambda_w,
                   self.alpha, self.zeta, self.lambda_cm)
        if any(not math.isfinite(v) or v < 0 for v in weights):
            raise ValueError("the initialization variance and penalty weights must be nonnegative and finite")
        if not math.isfinite(self.tail_value):
            raise ValueError("tail_value must be finite")


def _cost(prior, y, predicted, z0, w, cfg):
    mismatch = (predicted - y).square().mean(dim=(1, 2))
    magnitude = w.square().sum(dim=(1, 2))
    variation = w.diff(dim=1).square().sum(dim=(1, 2))
    return mismatch + cfg.lambda_n * prior.nll(z0) + cfg.lambda_w * (
        cfg.alpha * magnitude + cfg.zeta * variation
    )


def _warm_start(model, y, start, horizon, longest, cache, tail_value):
    if cache is None:
        context = y[start + 1 - model.context:start + 1]
        z0 = model.encode(context.unsqueeze(0))[0]
        return z0, y.new_zeros(horizon, 8)
    states, disturbances = cache
    # The previous longest fit ended at t-1 and began at t-1-longest.
    offset = longest - horizon + 1
    tail = disturbances.new_full((1, disturbances.shape[-1]), tail_value)
    return states[offset], torch.cat((disturbances[offset:], tail), dim=0)


def _jitter(center, cfg, generator):
    noise = torch.randn((cfg.restarts, *center.shape), dtype=center.dtype,
                        device=center.device, generator=generator)
    return (center + math.sqrt(cfg.init_variance) * noise).detach().requires_grad_(True)


@torch.enable_grad()
def _fit_window(model, prior, y, a, m, start_state, start_w, cfg, generator):
    z0 = _jitter(start_state, cfg, generator)
    w = _jitter(start_w, cfg, generator)
    commands = a.unsqueeze(0).expand(cfg.restarts, -1, -1)
    modes = m.unsqueeze(0).expand(cfg.restarts, -1)
    optimizer = torch.optim.Adam([z0, w], lr=cfg.step_size)
    for _ in range(cfg.steps):
        _, predicted = model.rollout(z0, commands, modes, w)
        objective = _cost(prior, y, predicted, z0, w, cfg)
        z0.grad, w.grad = torch.autograd.grad(objective.sum(), (z0, w))
        optimizer.step()

    with torch.no_grad():
        states, predicted = model.rollout(z0, commands, modes, w)
        costs = _cost(prior, y, predicted, z0, w, cfg)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite final window objective; check the model and input scales.")
        best = costs.argmin()
        selected = states[best]
        disagreement = (model.mode_head(selected) - model.mode_embedding(m)).square().sum()
        base = costs[best]
        augmented = base + cfg.lambda_cm * disagreement
        if not torch.isfinite(augmented):
            raise FloatingPointError("Nonfinite mode-augmented score.")
        return base, augmented, (selected, w[best])


def raw_scores(model, prior, y, a, m, config, seed=0):
    """Return endpoints and T1/T2 score matrices for one continuous standardized record."""
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    y = torch.as_tensor(y, dtype=dtype, device=device).detach()
    a = torch.as_tensor(a, dtype=dtype, device=device).detach()
    m = torch.as_tensor(m, device=device).detach()
    if y.ndim != 2 or a.ndim != 2 or y.shape[1] == 0 or a.shape[1] == 0:
        raise ValueError("sensors and commands must be two-dimensional arrays with channel columns")
    if m.ndim != 1 or len(m) != len(y) or len(a) not in (len(y), len(y) - 1):
        raise ValueError("a record needs T sensor/mode rows and T or T-1 command rows")
    if m.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) or (m < 0).any():
        raise ValueError("mode indices must be nonnegative integers")
    m = m.long()
    if not torch.isfinite(y).all() or not torch.isfinite(a).all():
        raise ValueError("sensors and commands must be finite")
    longest = max(config.horizons)
    first = model.context - 1 + longest
    if first >= len(y):
        raise ValueError(f"one scored endpoint needs at least {first + 1} readings")
    endpoints = np.arange(first, len(y), dtype=np.int64)
    base = y.new_empty(len(endpoints), len(config.horizons))
    augmented = torch.empty_like(base)
    generator = torch.Generator(device=device).manual_seed(seed)
    cache = None
    modes_before = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        for i, end in enumerate(endpoints.tolist()):
            next_cache = None
            for j, horizon in enumerate(config.horizons):
                start = end - horizon
                with torch.no_grad():
                    z, w = _warm_start(model, y, start, horizon, longest, cache, config.tail_value)
                b, s, fit = _fit_window(model, prior, y[start:end + 1], a[start:end],
                                        m[start:end + 1], z, w, config, generator)
                base[i, j], augmented[i, j] = b, s
                if horizon == longest:
                    next_cache = fit
            cache = next_cache
    finally:
        for module, previous in modes_before:
            module.training = previous
    return endpoints, base.cpu().numpy(), augmented.cpu().numpy()


def _score_matrix(raw, n_columns):
    matrix = np.asarray(raw, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != n_columns or not np.isfinite(matrix).all():
        raise ValueError("raw scores must be a finite endpoint-by-horizon matrix matching calibration")
    return matrix


def calibrate(raw, horizons, quantile=0.999):
    """Fit one scoring rule using retained, non-overlapping normal windows."""
    horizons = tuple(horizons)
    if not horizons or len(horizons) != len(set(horizons)):
        raise ValueError("calibration needs distinct horizon columns")
    matrix = _score_matrix(raw, len(horizons))
    if len(matrix) < 2 or not 0 < quantile < 1:
        raise ValueError("calibration needs at least two retained windows and a quantile strictly between 0 and 1")
    mean = matrix.mean(axis=0)
    sd = matrix.std(axis=0, ddof=0)
    if np.any(sd <= 0):
        raise ValueError("each horizon needs a positive nominal standard deviation")
    maxima = ((matrix - mean) / sd).max(axis=1)
    cutoff = np.quantile(maxima, quantile, method="linear")
    return {"horizons": list(horizons), "mean": mean.tolist(), "sd": sd.tolist(),
            "cutoff": float(cutoff), "quantile": quantile, "n_windows": len(matrix)}


def fit_calibration(base, augmented, horizons):
    """Calibrate T1 and T2 on disjoint windows after chronological scoring."""
    horizons = tuple(horizons)
    if not horizons:
        raise ValueError("calibration needs at least one horizon")
    base = _score_matrix(base, len(horizons))
    augmented = _score_matrix(augmented, len(horizons))
    if base.shape != augmented.shape:
        raise ValueError("T1 and T2 must share calibration endpoints and horizons")
    stride = max(horizons) + 1
    return {"T1": calibrate(base[::stride], horizons),
            "T2": calibrate(augmented[::stride], horizons)}


def apply_calibration(raw, calibration):
    """Standardize per horizon, take the maximum and apply a strict cutoff."""
    n = len(calibration["horizons"])
    matrix = _score_matrix(raw, n)
    mean = np.asarray(calibration["mean"], dtype=np.float64)
    sd = np.asarray(calibration["sd"], dtype=np.float64)
    cutoff = float(calibration["cutoff"])
    if mean.shape != (n,) or sd.shape != (n,) or not np.isfinite(mean).all():
        raise ValueError("invalid calibration moments")
    if np.any(sd <= 0) or not np.isfinite(sd).all() or not math.isfinite(cutoff):
        raise ValueError("invalid nominal standard deviations or cutoff")
    scores = ((matrix - mean) / sd).max(axis=1)
    return scores, scores > cutoff
