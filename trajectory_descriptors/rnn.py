"""Recurrent summary of a latent trajectory -- paper Appendix A.

The RNN is used purely as a feature extractor: it consumes the sequence
``z(t_1), ..., z(t_n)`` and its final hidden state ``h_n`` becomes a fixed-size
representation of the whole trajectory, which is then passed to the downstream
feed-forward network.  Unlike the geometric and topological descriptors it
captures longer-range dependencies and memory effects.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn


class RNNSummary(nn.Module):
    """LSTM/GRU encoder returning the final hidden state of a trajectory.

    Shapes
    ------
    input  ``(B, T, d)``
    output ``(B, hidden_dim * num_directions)``
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        cell: str = "lstm",
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        cell = cell.lower()
        if cell not in {"lstm", "gru", "rnn"}:
            raise ValueError(f"unknown recurrent cell: {cell!r}")

        factory = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.cell = cell
        self.hidden_dim = int(hidden_dim)
        self.num_directions = 2 if bidirectional else 1
        self.rnn = factory(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

    @property
    def output_dim(self) -> int:
        return self.hidden_dim * self.num_directions

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        if trajectory.dim() != 3:
            raise ValueError(
                f"expected (B, T, d) trajectories, got shape {tuple(trajectory.shape)}"
            )
        outputs, hidden = self.rnn(trajectory)
        if self.cell == "lstm":
            hidden = hidden[0]
        # hidden: (num_layers * num_directions, B, hidden_dim) -- keep the last layer.
        last = hidden.view(-1, self.num_directions, hidden.shape[1], self.hidden_dim)[-1]
        return torch.cat(list(last.unbind(dim=0)), dim=-1)

    @torch.no_grad()
    def embed(self, trajectories: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Embed numpy trajectories ``(S, T, d)`` without gradient tracking."""
        device = next(self.parameters()).device
        self.eval()
        chunks = []
        for start in range(0, len(trajectories), batch_size):
            batch = torch.as_tensor(
                np.asarray(trajectories[start : start + batch_size], dtype=np.float32),
                device=device,
            )
            chunks.append(self.forward(batch).cpu().numpy())
        return np.concatenate(chunks, axis=0)


__all__ = ["RNNSummary"]
