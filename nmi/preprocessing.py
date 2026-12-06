from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Record:
    y: np.ndarray
    a: np.ndarray
    m: np.ndarray

    def __post_init__(self):
        y, a, m = (np.asarray(v) for v in (self.y, self.a, self.m))
        if y.ndim != 2 or min(y.shape) < 1 or a.ndim != 2 or a.shape[1] < 1:
            raise ValueError("y and a must be nonempty matrices")
        if len(a) not in (len(y), len(y) - 1) or m.shape != (len(y),):
            raise ValueError("expected T modes and T or T-1 commands")
        if m.dtype.kind not in "iu" or m.min() < 0 or m.max() > np.iinfo(np.int64).max:
            raise ValueError("modes must be nonnegative integer codes")
        for name, values in (("y", y), ("a", a)):
            if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain finite real values")
        self.y = y.astype(np.float64, copy=False)
        self.a = a[:len(y)-1].astype(np.float64, copy=False)
        self.m = m.astype(np.int64, copy=False)


def preprocessing(record, mode_encoding, n_modes=None):
    if len(record.a) == 0:
        raise ValueError("Training requires at least one transition")
    seen = np.unique(record.m).tolist()
    if mode_encoding == "valves4":
        if max(seen) > 15 or n_modes not in (None, 16):
            raise ValueError("valves4 requires four trusted bits packed as integers 0..15")
        n_modes = 16
    elif mode_encoding == "categorical":
        n_modes = max(seen) + 1 if n_modes is None else n_modes
        if n_modes <= max(seen):
            raise ValueError("n_modes does not cover the training modes")
    else:
        raise ValueError(f"Unknown mode encoding: {mode_encoding}")
    state = {"n_modes": n_modes, "encoding": mode_encoding, "seen": seen}
    for key, array in (("y", record.y), ("a", record.a)):
        state[key + "_mean"] = array.mean(axis=0).tolist()
        sd = array.std(axis=0)
        state[key + "_sd"] = np.where(sd > 0, sd, 1.0).tolist()
    return state


def tensors(record, state):
    values = []
    for key, array in (("y", record.y), ("a", record.a)):
        if array.shape[1] != len(state[key + "_mean"]):
            raise ValueError(f"{key}: channel count does not match the training schema")
        x = torch.as_tensor((array - state[key + "_mean"]) / state[key + "_sd"], dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError(f"{key}: nonfinite standardized value")
        values.append(x)
    if record.m.max() >= state["n_modes"]:
        raise ValueError("A mode code exceeds the configured vocabulary")
    mapped = record.m.copy()
    if state["encoding"] == "valves4":
        seen = state["seen"]
        for mode in np.unique(mapped):
            val = int(mode)
            if val not in seen:
                mapped[record.m == val] = min(seen, key=lambda other: ((val ^ other).bit_count(), other))
    else:
        unseen = np.setdiff1d(mapped, state["seen"])
        if len(unseen):
            raise ValueError(f"Untrained categorical modes {unseen.tolist()}; supply a trained unknown-state mapping")
    return values[0], values[1], torch.from_numpy(mapped)
