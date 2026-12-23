"""Verbatim StepFinder (Zhu et al., KDD 2026) architecture, loss, and collator.

Inputs
    content_seq   float32 tensor [B, T, content_dim] (default 128)
    agent_seq     float32 tensor [B, T, agent_dim] (default 32)
    mask          float32 tensor [B, T] (1.0 = valid step, 0.0 = right padding)
    targets       int64 one-hot tensor [B, T]

Outputs
    logits          float32 tensor [B, T] of refined step-level error scores
    temporal_loss   scalar unweighted next-step MSE consistency loss
    total_loss      scalar CE + lambda_temporal * temporal_loss
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class TemporalFeatureExtraction(nn.Module):
    """Temporal Feature Extraction (TFE): LayerNorm -> 2-layer BiLSTM -> LayerNorm."""

    def __init__(
        self,
        content_dim: int = 128,
        hidden_dim: int = 64,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.input_ln = nn.LayerNorm(content_dim)
        self.bilstm = nn.LSTM(
            input_size=content_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.output_ln = nn.LayerNorm(hidden_dim * 2)

    def forward(self, content_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = content_seq.shape
        mask_f = mask.unsqueeze(-1).float()
        x = self.input_ln(content_seq) * mask_f
        lengths = mask.sum(dim=1).cpu().long().clamp(min=1)
        x_packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.bilstm(x_packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out_packed, batch_first=True, total_length=T
        )
        out = out * mask_f
        out = self.output_ln(out) * mask_f
        return out


class AgentAwareStepInteraction(nn.Module):
    """Agent-Aware Step Interaction (ASI): multi-head attention with cosine agent bias + global agent gate."""

    def __init__(
        self,
        hidden_dim: int = 128,
        agent_dim: int = 32,
        num_heads: int = 2,
        head_dim: int = 32,
        alpha: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.alpha = alpha
        self.W_Q = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.W_K = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.W_V = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.out_proj = nn.Linear(head_dim * num_heads, hidden_dim)
        self.gating = nn.Linear(agent_dim, hidden_dim)

    def forward(
        self,
        H_out: torch.Tensor,
        agent_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = H_out.shape
        mask_f = mask.unsqueeze(-1).float()
        Q = self.W_Q(H_out).view(B, T, self.num_heads, self.head_dim)
        K = self.W_K(H_out).view(B, T, self.num_heads, self.head_dim)
        V = self.W_V(H_out).view(B, T, self.num_heads, self.head_dim)

        E = torch.einsum("bthd,bshd->bhts", Q, K) / (self.head_dim**0.5)
        agent_norm = F.normalize(agent_seq, p=2, dim=-1)
        B_mat = torch.bmm(agent_norm, agent_norm.transpose(1, 2))

        attn_scores = E + self.alpha * B_mat.unsqueeze(1)
        attn_scores = attn_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)
        attn_probs = F.softmax(attn_scores, dim=-1)

        attn_out = torch.einsum("bhts,bshd->bthd", attn_probs, V)
        attn_out = attn_out.reshape(B, T, self.num_heads * self.head_dim)
        H_attn = (H_out + self.out_proj(attn_out)) * mask_f

        r_bar = (agent_seq * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-6)
        g = torch.sigmoid(self.gating(r_bar))
        H_final = H_attn * (1.0 + self.alpha * g.unsqueeze(1)) * mask_f
        return H_final


class StepLevelErrorScoring(nn.Module):
    """Preliminary MLP score + multi-scale temporal differencing + linear position bias + next-step head."""

    def __init__(
        self,
        hidden_dim: int = 128,
        scales: list[int] | None = None,
        beta: float = 0.9,
        gamma: float = 0.4,
    ) -> None:
        super().__init__()
        self.scales = list(scales) if scales is not None else [1, 2]
        self.beta = beta
        self.gamma = gamma
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.temporal_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _compute_multi_scale_diff(
        self,
        H: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = H.shape
        device = H.device
        all_diffs = []
        for s in self.scales:
            if T <= s:
                delta_norm = torch.zeros(B, T, device=device, dtype=H.dtype)
            else:
                if s == 1:
                    delta = H[:, 1:] - H[:, :-1]
                else:
                    delta = H[:, s:] - s * H[:, 1 : T - s + 1] + (s - 1) * H[:, : T - s]
                delta_norm = delta.norm(dim=-1)
                delta_norm = torch.cat(
                    [torch.zeros(B, s, device=device, dtype=delta_norm.dtype), delta_norm],
                    dim=1,
                )
            mean_val = (delta_norm * mask.float()).sum(dim=1, keepdim=True) / (
                mask.float().sum(dim=1, keepdim=True) + 1e-6
            )
            delta_norm = delta_norm / (mean_val + 1e-6)
            all_diffs.append(delta_norm)
        return sum(all_diffs) / len(all_diffs)

    def forward(
        self,
        H_final: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = H_final.shape
        logits = self.mlp(H_final).squeeze(-1)
        delta = self._compute_multi_scale_diff(H_final, mask)
        logits = logits + self.beta * delta

        t_idx = torch.arange(T, device=logits.device).float()
        b_t = -(t_idx / (T - 1 + 1e-6))
        logits = logits + self.gamma * b_t.unsqueeze(0)

        if T > 1:
            pred = self.temporal_head(H_final[:, :-1])
            target = H_final[:, 1:].detach()
            pred_mask = mask[:, 1:].unsqueeze(-1).float()
            temporal_loss = F.mse_loss(
                pred * pred_mask,
                target * pred_mask,
                reduction="sum",
            ) / (pred_mask.sum() + 1e-6)
        else:
            temporal_loss = torch.zeros((), device=H_final.device, dtype=H_final.dtype)

        return logits, temporal_loss


class StepFinder(nn.Module):
    """Full StepFinder model: TFE -> ASI -> StepLevelErrorScoring."""

    def __init__(
        self,
        content_dim: int = 128,
        agent_dim: int = 32,
        hidden_dim: int = 64,
        num_heads: int = 2,
        head_dim: int = 32,
        alpha: float = 0.1,
        beta: float = 0.9,
        gamma: float = 0.4,
        scales: list[int] | None = None,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.tfe = TemporalFeatureExtraction(
            content_dim=content_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.asi = AgentAwareStepInteraction(
            hidden_dim=hidden_dim * 2,
            agent_dim=agent_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            alpha=alpha,
        )
        self.scoring = StepLevelErrorScoring(
            hidden_dim=hidden_dim * 2,
            scales=scales if scales is not None else [1, 2],
            beta=beta,
            gamma=gamma,
        )

    def forward(
        self,
        content_seq: torch.Tensor,
        agent_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H_out = self.tfe(content_seq, mask)
        H_final = self.asi(H_out, agent_seq, mask)
        return self.scoring(H_final, mask)


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    temporal_loss: torch.Tensor,
    lambda_temporal: float = 0.9,
) -> torch.Tensor:
    """Joint StepFinder loss: trajectory-level CE + lambda_temporal * temporal_loss."""
    target_idx = targets.argmax(dim=1)
    logits_masked = logits.masked_fill(~mask.bool(), -1e9)
    ce_loss = F.cross_entropy(logits_masked, target_idx)
    return ce_loss + lambda_temporal * temporal_loss


class SequenceDataset(Dataset):
    """Indexable list wrapper for StepFinder feature payloads."""

    def __init__(self, data: list[dict[str, Any]]) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.data[idx]


def sequence_collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Right-pad variable-length trajectories with float32 validity mask."""
    batch_size = len(batch)
    T_max = max(sample["content_features"].shape[0] for sample in batch)
    D_content = batch[0]["content_features"].shape[1]
    D_agent = batch[0]["agent_features"].shape[1]

    content_seq = torch.zeros((batch_size, T_max, D_content), dtype=torch.float32)
    agent_seq = torch.zeros((batch_size, T_max, D_agent), dtype=torch.float32)
    mistake_labels = torch.zeros((batch_size, T_max), dtype=torch.long)
    mask = torch.zeros((batch_size, T_max), dtype=torch.float32)

    for i, sample in enumerate(batch):
        L = sample["content_features"].shape[0]
        content_seq[i, :L] = torch.as_tensor(sample["content_features"], dtype=torch.float32)
        agent_seq[i, :L] = torch.as_tensor(sample["agent_features"], dtype=torch.float32)
        mistake_labels[i, :L] = torch.as_tensor(sample["mistake_labels"], dtype=torch.long)
        mask[i, :L] = 1.0

    return {
        "content_seq": content_seq,
        "agent_seq": agent_seq,
        "mistake_labels": mistake_labels,
        "mask": mask,
    }
