# swarm_optimization/policy_network.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


_ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": _tanh,
    "relu": _relu,
}


@dataclass(frozen=True)
class ParamBlock:
    name: str
    start: int
    end: int
    shape: Tuple[int, ...]


class FixedMLPPolicy:
    """
    Fixed-topology MLP policy in NumPy.

    Flat vector theta layout:
      [W0(flat), b0, W1(flat), b1, ..., W_last(flat), b_last]
    where W are stored row-major and reshaped to (out_dim, in_dim).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        activation: str = "tanh",
    ):
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)

        act_name = str(activation).strip().lower()
        if act_name not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Allowed: {sorted(_ACTIVATIONS)}")
        self.act = _ACTIVATIONS[act_name]

        dims = [self.input_dim] + list(self.hidden_sizes) + [self.output_dim]

        blocks: List[ParamBlock] = []
        idx = 0
        for li in range(len(dims) - 1):
            in_d, out_d = int(dims[li]), int(dims[li + 1])

            w_n = out_d * in_d
            blocks.append(ParamBlock(name=f"W{li}", start=idx, end=idx + w_n, shape=(out_d, in_d)))
            idx += w_n

            b_n = out_d
            blocks.append(ParamBlock(name=f"b{li}", start=idx, end=idx + b_n, shape=(out_d,)))
            idx += b_n

        self.blocks = blocks
        self._num_params = int(idx)

    @property
    def num_params(self) -> int:
        return int(self._num_params)

    def _unpack_views(self, theta: np.ndarray) -> List[np.ndarray]:
        t = np.asarray(theta, dtype=np.float64)
        if t.ndim != 1 or t.size != self._num_params:
            raise ValueError(f"theta must be 1D of size {self._num_params}, got shape={t.shape}")

        out: List[np.ndarray] = []
        for blk in self.blocks:
            out.append(t[blk.start : blk.end].reshape(blk.shape))
        return out

    def forward(self, obs: np.ndarray, theta: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if x.ndim != 1 or x.size != self.input_dim:
            raise ValueError(f"obs must be 1D of size {self.input_dim}, got shape={x.shape}")

        params = self._unpack_views(theta)
        h = x
        n_layers = len(params) // 2

        for li in range(n_layers):
            W = params[2 * li]
            b = params[2 * li + 1]
            h = W @ h + b
            if li != (n_layers - 1):
                h = self.act(h)

        return h.astype(np.float64, copy=False)
