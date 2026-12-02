from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class MultiHeadBilinearAttention(nn.Module):
    """The learned window attention module used by the DNABERT-2 experiments."""

    def __init__(self, embedding_dim: int = 768, n_heads: int = 4, head_dim: int = 128) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.query = nn.Linear(embedding_dim, n_heads * head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, n_heads * head_dim, bias=False)

    def similarities(
        self, query: torch.Tensor, windows: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = torch.ones(windows.shape[:2], dtype=torch.bool, device=windows.device)
        batch, n_windows, _ = windows.shape
        q = self.query(query).view(batch, self.n_heads, -1)
        k = self.key(windows).view(batch, n_windows, self.n_heads, -1).transpose(1, 2)
        logits = torch.einsum("bhd,bhwd->bhw", q, k) / math.sqrt(k.shape[-1])
        logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
        all_masked = ~mask.any(dim=1)
        if all_masked.any():
            logits[all_masked] = 0.0
        weights = torch.softmax(logits, dim=-1).mean(dim=1).masked_fill(~mask, 0.0)
        query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True).clamp_min(1e-9)
        window_norm = torch.linalg.vector_norm(windows, dim=-1).clamp_min(1e-9)
        cosine = torch.einsum("bd,bwd->bw", query, windows) / (query_norm * window_norm)
        cosine = cosine.masked_fill(~mask, 0.0)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean_score = (cosine * mask).sum(dim=1, keepdim=True) / count
        attention_score = (cosine * weights).sum(dim=1, keepdim=True)
        maximum = cosine.masked_fill(~mask, float("-inf")).max(dim=1, keepdim=True).values
        max_score = torch.where(all_masked[:, None], torch.zeros_like(maximum), maximum)
        return mean_score, attention_score, max_score

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path | str,
        embedding_dim: int = 768,
        device: str | torch.device = "cpu",
    ) -> "MultiHeadBilinearAttention":
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        state = payload.get("state_dict", payload)
        state = {
            key.removeprefix("module.").replace("q.weight", "query.weight").replace("k.weight", "key.weight"): value
            for key, value in state.items()
        }
        model = cls(embedding_dim=embedding_dim)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return model
