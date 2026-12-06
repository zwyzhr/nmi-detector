import math

import torch
from torch import nn


class NMIModel(nn.Module):
    state_dim = 32
    disturbance_dim = 8

    def __init__(self, n_sensors, n_commands, n_modes, context=10):
        super().__init__()
        if min(n_sensors, n_commands, n_modes, context) < 1:
            raise ValueError("Sensor, command, mode and context dimensions must be positive.")
        self.n_sensors, self.n_commands, self.n_modes = n_sensors, n_commands, n_modes
        self.context = context
        kernel = min(5, context)
        stride = 2 if context >= 3 else 1
        padding = 1 if context >= 3 else 0
        inner = (context + 2 * padding - kernel) // stride + 1
        extra = context - ((inner - 1) * stride - 2 * padding + kernel)
        self.encoder = nn.Sequential(
            nn.Conv1d(n_sensors, 32, kernel, stride=stride, padding=padding),
            nn.ReLU(),
            nn.Conv1d(32, self.state_dim, inner),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(self.state_dim, 32, inner),
            nn.ReLU(),
            nn.ConvTranspose1d(32, n_sensors, kernel, stride=stride,
                               padding=padding, output_padding=extra),
        )
        self.command_embedding = nn.Linear(n_commands, 16)
        self.mode_embedding = nn.Embedding(n_modes, 16)
        self.gru = nn.GRUCell(16 + self.disturbance_dim, self.state_dim)
        self.film = nn.Linear(16, 2 * self.state_dim)
        nn.init.normal_(self.film.weight, std=0.01)
        nn.init.zeros_(self.film.bias)
        self.observation_head = nn.Sequential(
            nn.Linear(self.state_dim, 64), nn.ReLU(), nn.Linear(64, n_sensors)
        )
        self.mode_head = nn.Sequential(
            nn.Linear(self.state_dim, 32), nn.ReLU(), nn.Linear(32, 16)
        )

    def encode(self, y_context):
        """Encode the sensor context ending at the window origin."""
        if y_context.ndim != 3 or y_context.shape[1:] != (self.context, self.n_sensors):
            raise ValueError("Encoder input must contain exactly one full sensor context.")
        return self.encoder(y_context.transpose(1, 2)).squeeze(-1)

    def reconstruct(self, y_context):
        z = self.encode(y_context)
        return self.decoder(z.unsqueeze(-1)).transpose(1, 2)

    def rollout(self, z0, a, m, w):
        """Return H+1 states and readings; the endpoint mode is reserved for T2."""
        if a.ndim != 3:
            raise ValueError("Commands must have shape [batch, horizon, commands].")
        batch, horizon, width = a.shape
        if (width != self.n_commands or z0.shape != (batch, self.state_dim)
                or m.shape != (batch, horizon + 1)
                or w.shape != (batch, horizon, self.disturbance_dim)):
            raise ValueError("A rollout requires H commands/disturbances and H+1 modes.")
        inputs = torch.cat((self.command_embedding(a), w), dim=-1)
        scale, shift = self.film(self.mode_embedding(m[:, :horizon])).chunk(2, dim=-1)
        states = [z0]
        for step in range(horizon):
            hidden = self.gru(inputs[:, step], states[-1])
            states.append((1 + scale[:, step]) * hidden + shift[:, step])
        states = torch.stack(states, dim=1)
        return states, self.observation_head(states)


class StatePrior(nn.Module):
    """Eight-component Gaussian mixture with covariance F F^T + diag(v)."""

    components, dimension, rank = 8, 32, 4

    def __init__(self):
        super().__init__()
        k, d, r = self.components, self.dimension, self.rank
        self.register_buffer("weights", torch.zeros(k))
        self.register_buffer("means", torch.zeros(k, d))
        self.register_buffer("factors", torch.zeros(k, d, r))
        self.register_buffer("variances", torch.ones(k, d))
        self.register_buffer("_whitener", torch.empty(k, d, d), persistent=False)
        self.register_buffer("_log_peak", torch.empty(k), persistent=False)
        self._ready = False
        self.register_load_state_dict_post_hook(self._after_load)

    @staticmethod
    def _density_terms(weights, factors, variances):
        cov = factors @ factors.mT + torch.diag_embed(variances)
        chol = torch.linalg.cholesky(cov)
        eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
        whitener = torch.linalg.solve_triangular(chol, eye.expand_as(cov), upper=False).mT
        log_peak = (weights.log() - chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                    - 0.5 * cov.shape[-1] * math.log(2 * math.pi))
        return whitener, log_peak

    @staticmethod
    def _component_logs(z, means, whitener, log_peak):
        diff = z[:, None, :] - means
        whitened = torch.einsum("nkd,kde->nke", diff, whitener)
        return log_peak - 0.5 * whitened.square().sum(-1)

    def _after_load(self, module, incompatible_keys):
        self._refresh()

    @torch.no_grad()
    def _refresh(self):
        self._ready = bool((self.weights > 0).all())
        if self._ready:
            whitener, log_peak = self._density_terms(
                self.weights.double(), self.factors.double(), self.variances.double())
            self._whitener.copy_(whitener)
            self._log_peak.copy_(log_peak)

    @torch.no_grad()
    def fit(self, encodings, seed=0, max_iter=40):
        """Fit by mixture responsibilities and factor-analysis EM updates on CPU."""
        x = encodings.detach().to(device="cpu", dtype=torch.float64)
        k, d, r = self.components, self.dimension, self.rank
        if x.ndim != 2 or x.shape[1] != d or len(x) < k:
            raise ValueError("The prior requires at least eight 32-dimensional encodings.")
        if not torch.isfinite(x).all() or max_iter < 1:
            raise ValueError("Prior inputs must be finite and max_iter must be positive.")
        origin = x.mean(0)
        x = x - origin
        generator = torch.Generator().manual_seed(seed)
        centers = [x[torch.randint(len(x), (), generator=generator)]]
        distances = torch.full((len(x),), torch.inf, dtype=x.dtype)
        for _ in range(1, k):
            distances = torch.minimum(distances, (x - centers[-1]).square().sum(-1))
            if distances.sum() > 0:
                index = torch.multinomial(distances, 1, generator=generator).item()
            else:
                index = torch.randint(len(x), (), generator=generator).item()
            centers.append(x[index])
        means = torch.stack(centers)
        floor = 1e-4
        spectrum, basis = torch.linalg.eigh(x.T @ x / len(x))
        noise = spectrum[:-r].mean().clamp_min(floor)
        initial = basis[:, -r:] * (spectrum[-r:] - noise).clamp_min(0).sqrt()
        factors = initial.expand(k, d, r).clone()
        residual = (x.square().mean(0) - initial.square().sum(-1)).clamp_min(floor)
        variances = residual.expand(k, d).clone()
        weights = x.new_full((k,), 1 / k)
        previous = None
        eye = torch.eye(r, dtype=x.dtype)
        for _ in range(max_iter):
            whitener, peak = self._density_terms(weights, factors, variances)
            mass, first, second = x.new_zeros(k), x.new_zeros(k, d), x.new_zeros(k, d, d)
            likelihood = 0.0
            for block in x.split(4096):
                logs = self._component_logs(block, means, whitener, peak)
                resp = logs.softmax(dim=1).T
                mass += resp.sum(1)
                first += resp @ block
                second += block.T @ (resp[:, :, None] * block)
                likelihood += logs.logsumexp(1).sum().item()
            average = likelihood / len(x)
            if previous is not None and abs(average - previous) <= 1e-5:
                break
            previous = average
            active = mass > 1e-8
            mass = mass.clamp_min(1e-8)
            weights = mass / mass.sum()
            means = torch.where(active[:, None], first / mass[:, None], means)
            cov = second / mass[:, None, None] - means[:, :, None] * means[:, None, :]
            # E[h|z] = beta (z-mu) for the latent 4-dimensional factor h.
            beta = (factors.mT @ whitener) @ whitener.mT
            cross = cov @ beta.mT
            hidden = eye - beta @ factors + beta @ cross
            updated = torch.linalg.solve(hidden[active], cross[active].mT).mT
            factors[active] = updated
            diagonal = cov[active].diagonal(dim1=-2, dim2=-1)
            variances[active] = (diagonal - (updated * cross[active]).sum(-1)).clamp_min(floor)
        self.weights.copy_(weights)
        self.means.copy_(means + origin)
        self.factors.copy_(factors)
        self.variances.copy_(variances)
        self._refresh()
        return self

    def nll(self, z):
        """Differentiable negative log-density for candidate starting states."""
        if not self._ready:
            raise RuntimeError("Fit or load a nominal state prior before scoring.")
        if z.ndim != 2 or z.shape[1] != self.dimension:
            raise ValueError("Expected a batch of 32-dimensional starting states.")
        logs = self._component_logs(z, self.means, self._whitener, self._log_peak)
        return -logs.logsumexp(dim=-1)
