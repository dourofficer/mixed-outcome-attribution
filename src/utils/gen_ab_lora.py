"""Shared core for generative two-LoRA Bayes-factor attribution (DExperts-style).

Inputs
    records       normalized rollout dicts (id, task_id, split, prompt, steps, outcome_y, ...)
    model         HuggingFace CausalLM (e.g., Qwen3_5ForCausalLM)
    tokenizer     fast HuggingFace tokenizer supporting return_offsets_mapping=True

Outputs
    format_and_encode_trace   tokenizes prompt + steps with exact per-step token spans and prompt masking
    LoRALinear, inject_lora   pure-PyTorch multi-adapter LoRA with instant adapter switching ("A"/"B"/None)
    save_lora_adapter / load_lora_adapter  compact adapter-only checkpoint I/O
    compute_masked_lm_loss    exact masked CE loss running lm_head only on unmasked solution tokens
    score_trace_step_logprobs exact per-step conditional log-likelihoods log p(s_t | x, s_<t)
    build_actprm_arm_splits   deterministic split builders for mixed_within_task, pooled_matched, pooled_full
    fit_val_calibrator        2-parameter val-outcome logistic calibrator (zero step labels)
    compute_all_readouts      primary prob_drop readout + diagnostic and single-adapter ablations
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch.utils.checkpoint import checkpoint


STEP_SEPARATOR = "\n\n"


@dataclass
class EncodedTrace:
    """Tokenized trace with exact prompt mask and per-step token spans."""

    input_ids: list[int]
    labels: list[int]
    prompt_len: int
    step_spans: list[tuple[int, int]]  # (start_tok, end_tok) in input_ids, half-open
    truncated: bool


def format_prompt_prefix(prompt: str) -> str:
    """Unified prompt prefix used across ActPRM, PRM800K, and ProcessBench."""
    return f"Problem:\n{prompt.strip()}\n\nSolution:\n"


def format_and_encode_trace(
    prompt: str,
    steps: Sequence[str],
    tokenizer,
    max_seq_len: int = 4096,
    append_eos: bool = True,
) -> EncodedTrace:
    """Tokenize (prompt, steps) with exact step token spans and prompt loss masking.

    Uses character offset mapping on the concatenated string so tokenization matches exact
    autoregressive generation while assigning every solution token unambiguously to its step.
    Step t owns [step_char_start[t], step_char_start[t+1]) (so the trailing '\\n\\n' delimiter
    after step t belongs to step t as its end-of-step marker), and the final step owns up to
    the end of the solution (excluding any appended EOS token from step spans, though EOS is
    included in SFT labels).
    """
    if len(steps) == 0:
        raise ValueError("Trace must contain at least one step")

    prefix = format_prompt_prefix(prompt)
    parts: list[str] = [prefix]
    step_char_starts: list[int] = []
    cursor = len(prefix)
    for idx, step in enumerate(steps):
        if idx > 0:
            parts.append(STEP_SEPARATOR)
            cursor += len(STEP_SEPARATOR)
        step_char_starts.append(cursor)
        s = str(step)
        parts.append(s)
        cursor += len(s)
    full_text = "".join(parts)
    total_chars = len(full_text)

    # Character region owned by each step: [region_start, region_end)
    region_ends = [step_char_starts[i + 1] for i in range(len(steps) - 1)] + [total_chars]

    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    # Assign each token to prompt (-1) or step index 0..T-1 using token start offset.
    # Tokens whose entire span lies inside prefix (end <= len(prefix)) belong to prompt.
    prefix_len_chars = len(prefix)
    tok_owner: list[int] = []
    cur_step = 0
    num_steps = len(steps)
    for tok_s, tok_e in offsets:
        if tok_e <= prefix_len_chars:
            tok_owner.append(-1)
        else:
            # Advance step pointer while token starts at or after current step's region end.
            ref_pos = max(tok_s, prefix_len_chars)
            while cur_step + 1 < num_steps and ref_pos >= region_ends[cur_step]:
                cur_step += 1
            tok_owner.append(cur_step)

    # Ensure at least 1 prompt token exists so the first solution token has a predecessor.
    prompt_len = 0
    while prompt_len < len(tok_owner) and tok_owner[prompt_len] == -1:
        prompt_len += 1
    if prompt_len == 0 and len(input_ids) > 0:
        prompt_len = 1
        tok_owner[0] = -1

    eos_id = getattr(tokenizer, "eos_token_id", None)
    has_eos = False
    if append_eos and eos_id is not None:
        input_ids.append(int(eos_id))
        tok_owner.append(-2)  # EOS belongs to SFT loss, not any step span
        has_eos = True

    truncated = False
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        tok_owner = tok_owner[:max_seq_len]
        truncated = True
        has_eos = False

    labels = [-100 if o == -1 else tid for tid, o in zip(input_ids, tok_owner)]

    # Build contiguous half-open spans [start, end) for each step 0..T-1
    step_spans: list[tuple[int, int]] = []
    pos = prompt_len
    n_sol_toks = len(input_ids) - (1 if has_eos else 0)
    for s_idx in range(num_steps):
        start = pos
        while pos < n_sol_toks and tok_owner[pos] <= s_idx:
            if tok_owner[pos] == s_idx:
                pos += 1
            else:
                break
        step_spans.append((start, pos))

    return EncodedTrace(
        input_ids=input_ids,
        labels=labels,
        prompt_len=prompt_len,
        step_spans=step_spans,
        truncated=truncated,
    )


# ==================== Pure-PyTorch Multi-Adapter LoRA ====================


class LoRALinear(nn.Module):
    """Drop-in wrapper around a frozen nn.Linear supporting multiple named LoRA adapters."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int,
        alpha: float,
        dropout: float = 0.05,
        adapter_names: Sequence[str] = ("default",),
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.ModuleDict()
        self.lora_B = nn.ModuleDict()
        self.active_adapter: str | None = None

        device = base_layer.weight.device
        for name in adapter_names:
            self.add_adapter(name, device=device)
        if adapter_names:
            self.active_adapter = adapter_names[0]

    def add_adapter(self, name: str, device: torch.device | None = None) -> None:
        dev = device if device is not None else self.base_layer.weight.device
        a = nn.Linear(self.base_layer.in_features, self.r, bias=False, device=dev, dtype=torch.float32)
        b = nn.Linear(self.r, self.base_layer.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        nn.init.zeros_(b.weight)
        self.lora_A[name] = a
        self.lora_B[name] = b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.active_adapter is not None:
            a = self.lora_A[self.active_adapter]
            b = self.lora_B[self.active_adapter]
            x_d = self.dropout(x)
            delta = b(a(x_d.to(a.weight.dtype))) * self.scaling
            out = out + delta.to(out.dtype)
        return out


def inject_lora(
    model: nn.Module,
    target_modules: Iterable[str],
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    adapter_names: Sequence[str] = ("default",),
    exclude_names: Iterable[str] = ("lm_head",),
) -> tuple[list[str], int]:
    """Freeze base model and replace matching nn.Linear modules with LoRALinear."""
    target_set = set(target_modules)
    exclude_set = set(exclude_names)

    for p in model.parameters():
        p.requires_grad = False

    replaced: list[str] = []
    # Collect first to avoid mutating module tree during iteration
    to_replace: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if leaf in target_set and leaf not in exclude_set and full_name not in exclude_set:
            parent_name = ".".join(full_name.split(".")[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            to_replace.append((parent, leaf, full_name, module))

    for parent, leaf, full_name, linear in to_replace:
        wrapped = LoRALinear(linear, r=r, alpha=alpha, dropout=dropout, adapter_names=adapter_names)
        setattr(parent, leaf, wrapped)
        replaced.append(full_name)

    if not replaced:
        raise RuntimeError(f"No linear modules matched target_modules={sorted(target_set)}")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return replaced, n_trainable


def set_active_adapter(
    model: nn.Module,
    adapter_name: str | None,
    trainable: bool = False,
) -> list[nn.Parameter]:
    """Switch active adapter on all LoRALinear modules and optionally mark it trainable."""
    trainable_params: list[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            if adapter_name is not None and adapter_name not in m.lora_A:
                raise KeyError(f"Adapter {adapter_name!r} not found in LoRALinear (has {list(m.lora_A.keys())})")
            m.active_adapter = adapter_name
            for name in m.lora_A:
                req = trainable and (name == adapter_name)
                m.lora_A[name].weight.requires_grad = req
                m.lora_B[name].weight.requires_grad = req
                if req:
                    trainable_params.extend([m.lora_A[name].weight, m.lora_B[name].weight])
    return trainable_params


def get_adapter_state_dict(model: nn.Module, adapter_name: str) -> dict[str, torch.Tensor]:
    """Extract only the weights of one named LoRA adapter (moved to CPU)."""
    state: dict[str, torch.Tensor] = {}
    for full_name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            state[f"{full_name}.lora_A"] = m.lora_A[adapter_name].weight.detach().cpu().clone()
            state[f"{full_name}.lora_B"] = m.lora_B[adapter_name].weight.detach().cpu().clone()
    return state


def save_lora_adapter(
    model: nn.Module,
    adapter_name: str,
    path: Path,
    metadata: dict | None = None,
) -> None:
    """Save a single LoRA adapter state dict and optional metadata to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "adapter_name": adapter_name,
        "state_dict": get_adapter_state_dict(model, adapter_name),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_lora_adapter(model: nn.Module, adapter_name: str, path: Path) -> dict:
    """Load a saved LoRA adapter state dict into the named slot of an injected model."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    loaded = 0
    for full_name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            if adapter_name not in m.lora_A:
                m.add_adapter(adapter_name)
            k_a = f"{full_name}.lora_A"
            k_b = f"{full_name}.lora_B"
            if k_a not in state or k_b not in state:
                raise KeyError(f"Missing keys {k_a}/{k_b} in adapter checkpoint {path}")
            m.lora_A[adapter_name].weight.data.copy_(state[k_a].to(m.lora_A[adapter_name].weight.device))
            m.lora_B[adapter_name].weight.data.copy_(state[k_b].to(m.lora_B[adapter_name].weight.device))
            loaded += 1
    if loaded == 0:
        raise RuntimeError("load_lora_adapter found zero LoRALinear modules in model")
    return payload.get("metadata", {})


# ==================== Memory-Efficient Exact LM Loss & Step Log-Probs ====================


def _get_backbone_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return (text_backbone, lm_head) for CausalLM models (e.g., Qwen3_5ForCausalLM, GPT2, custom)."""
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        return model.model, model.lm_head
    raise AttributeError(f"Model {type(model).__name__} must expose .model and .lm_head")


def compute_masked_lm_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, int]:
    """Compute exact masked causal LM cross-entropy loss running lm_head only on valid tokens.

    Mathematically identical to F.cross_entropy(logits[:, :-1], labels[:, 1:], ignore_index=-100),
    but avoids projecting masked prompt/pad tokens through the 248k-vocab lm_head and chunks the
    projection to keep peak VRAM low.
    """
    backbone, lm_head = _get_backbone_and_lm_head(model)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return hidden.sum() * 0.0, 0

    valid_hidden = shift_hidden[valid]
    valid_targets = shift_labels[valid]

    def _chunk_nll_sum(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_chunk)
        return F.cross_entropy(logits_c.float(), t_chunk, reduction="sum")

    total_nll = valid_hidden.new_zeros((), dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and valid_hidden.requires_grad and (n_valid > chunk_size)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_c = valid_hidden[start:end]
        t_c = valid_targets[start:end]
        if use_ckpt:
            total_nll = total_nll + checkpoint(_chunk_nll_sum, h_c, t_c, use_reentrant=False)
        else:
            total_nll = total_nll + _chunk_nll_sum(h_c, t_c)

    return total_nll / float(n_valid), n_valid


@torch.no_grad()
def score_trace_step_logprobs(
    model: nn.Module,
    encoded: EncodedTrace,
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-step conditional log-likelihoods log p(s_t | x, s_<t) for one trace.

    Returns (step_logps, step_tok_lens), each shape [num_steps].
    """
    ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    backbone, lm_head = _get_backbone_and_lm_head(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    hidden = hidden[0]  # [L, H]

    # Collect only positions needed for step spans: token at pos in [s, e) is predicted by hidden[pos - 1]
    spans = encoded.step_spans
    num_steps = len(spans)
    step_logps = np.zeros(num_steps, dtype=np.float64)
    step_tok_lens = np.zeros(num_steps, dtype=np.int64)

    sol_start = min((s for s, e in spans if e > s), default=0)
    sol_end = max((e for s, e in spans if e > s), default=0)
    if sol_end <= sol_start:
        return step_logps, step_tok_lens

    if sol_start < 1:
        raise ValueError(f"First solution token must be at index >= 1, got {sol_start}")

    pred_hidden = hidden[sol_start - 1 : sol_end - 1]  # [N_sol, H]
    target_ids = ids[0, sol_start:sol_end]  # [N_sol]
    n_sol = int(target_ids.numel())

    tok_logps = torch.empty(n_sol, dtype=torch.float32, device=device)
    for start in range(0, n_sol, chunk_size):
        end = min(start + chunk_size, n_sol)
        logits_c = lm_head(pred_hidden[start:end])
        nll_c = F.cross_entropy(logits_c.float(), target_ids[start:end], reduction="none")
        tok_logps[start:end] = -nll_c

    tok_logps_np = tok_logps.cpu().numpy().astype(np.float64)
    for t, (s, e) in enumerate(spans):
        if e > s:
            lo = s - sol_start
            hi = e - sol_start
            step_logps[t] = float(np.sum(tok_logps_np[lo:hi]))
            step_tok_lens[t] = int(e - s)
    return step_logps, step_tok_lens


def compute_trace_step_logprobs_and_nll(
    model: nn.Module,
    encoded: EncodedTrace,
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Differentiable per-step log-likelihoods and exact masked causal LM NLL for one trace.

    Returns:
        step_logps   [num_steps] float32 tensor with exact sum_{tok in step_t} log p(tok | <tok)
        mean_nll     scalar float32 tensor matching compute_masked_lm_loss over all unmasked tokens
        n_valid_nll  number of unmasked NLL tokens (solution tokens + optional EOS)
    """
    ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=device)
    labels = torch.tensor([encoded.labels], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    backbone, lm_head = _get_backbone_and_lm_head(model)
    out = backbone(input_ids=ids, attention_mask=attn, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    hidden_0 = hidden[0]  # [L, H]

    shift_labels = labels[0, 1:]  # [L - 1]
    valid = shift_labels != -100
    valid_pos = torch.nonzero(valid, as_tuple=False).squeeze(-1)  # indices in [0, L-2] predicting token idx+1
    n_valid = int(valid_pos.numel())

    spans = encoded.step_spans
    num_steps = len(spans)
    if n_valid == 0:
        zero = hidden_0.sum().float() * 0.0
        return zero.expand(num_steps), zero, 0

    pred_hidden = hidden_0[valid_pos]  # [n_valid, H]
    target_ids = shift_labels[valid_pos]  # [n_valid]

    def _chunk_tok_logps(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_chunk)
        return -F.cross_entropy(logits_c.float(), t_chunk, reduction="none")

    use_ckpt = torch.is_grad_enabled() and pred_hidden.requires_grad and (n_valid > chunk_size)
    chunks: list[torch.Tensor] = []
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        h_c = pred_hidden[start:end]
        t_c = target_ids[start:end]
        if use_ckpt:
            chunks.append(checkpoint(_chunk_tok_logps, h_c, t_c, use_reentrant=False))
        else:
            chunks.append(_chunk_tok_logps(h_c, t_c))
    valid_tok_logps = torch.cat(chunks, dim=0)  # [n_valid], float32

    mean_nll = -valid_tok_logps.sum() / float(n_valid)

    # Scatter valid token log-probs into a length-L vector indexed by target token position
    full_tok_logps = valid_tok_logps.new_zeros((len(encoded.input_ids),))
    full_tok_logps = full_tok_logps.scatter(0, valid_pos + 1, valid_tok_logps)

    step_vals: list[torch.Tensor] = []
    zero_scalar = valid_tok_logps.new_zeros(())
    for s, e in spans:
        if e > s:
            step_vals.append(full_tok_logps[s:e].sum())
        else:
            step_vals.append(zero_scalar)
    step_logps = torch.stack(step_vals, dim=0) if step_vals else valid_tok_logps.new_zeros((0,))
    return step_logps, mean_nll, n_valid


def aggregate_step_scores(
    step_llr: torch.Tensor,
    mode: str = "sum",
    kappa: float = 0.5,
) -> torch.Tensor:
    """Aggregate per-step log-ratios into a trajectory score (higher = more likely pass).

    Modes:
        sum:      sum_t ell_t
        soft_min: -(logsumexp(-kappa * ell) - log(T)) / kappa
                  Scale-preserving smooth min with zero length bias at ell == 0.
    """
    if step_llr.numel() == 0:
        return step_llr.new_zeros(())
    if mode == "sum":
        return step_llr.sum()
    if mode == "soft_min":
        if kappa <= 0.0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        t_len = float(step_llr.numel())
        return -(torch.logsumexp(-kappa * step_llr, dim=0) - math.log(t_len)) / float(kappa)
    raise ValueError(f"Unknown aggregation mode: {mode!r}")


def pairwise_contrastive_loss(
    a_pos: torch.Tensor,
    b_pos: torch.Tensor,
    a_neg: torch.Tensor,
    b_neg: torch.Tensor,
    mode: str = "sum",
    beta: float = 0.05,
    kappa: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Within-task Bradley-Terry / DPO pairwise contrastive loss on (tau^+, tau^-).

    Returns (loss, raw_margin, delta_pos, delta_neg), where
        raw_margin = delta_pos - delta_neg
        loss       = -log sigmoid(beta * raw_margin) = softplus(-beta * raw_margin).
    """
    delta_pos = aggregate_step_scores(a_pos - b_pos, mode=mode, kappa=kappa)
    delta_neg = aggregate_step_scores(a_neg - b_neg, mode=mode, kappa=kappa)
    raw_margin = delta_pos - delta_neg
    loss = F.softplus(-float(beta) * raw_margin)
    return loss, raw_margin, delta_pos, delta_neg


# ==================== Arm Data Split Builders ====================


def build_actprm_stage1_and_pairs(
    train_rows: Sequence[dict],
    n_stage1_pass_tasks: int = 2500,
    n_stage1_fail_tasks: int = 2500,
    seed: int = 20261209,
) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """Build task-disjoint Stage-1 balanced non-mixed traces and Stage-2 mixed (pos, neg) pairs.

    Stage 1 samples n_stage1_pass_tasks all-pass tasks + n_stage1_fail_tasks all-fail tasks
    strictly from non-mixed tasks (5,000 pass + 5,000 fail = 10,000 traces on ActPRM K=2),
    guaranteeing zero task overlap with Stage 2's mixed tasks (I_mix).
    """
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in train_rows:
        by_task[str(r["task_id"])].append(r)

    all_pass_tids: list[str] = []
    all_fail_tids: list[str] = []
    mixed_pairs: list[tuple[dict, dict]] = []

    for tid in sorted(by_task.keys()):
        trs = sorted(by_task[tid], key=lambda x: str(x["id"]))
        pos_t = [r for r in trs if int(r["outcome_y"]) == 1]
        neg_t = [r for r in trs if int(r["outcome_y"]) == 0]
        if pos_t and neg_t:
            for p in pos_t:
                for n in neg_t:
                    mixed_pairs.append((p, n))
        elif pos_t:
            all_pass_tids.append(tid)
        elif neg_t:
            all_fail_tids.append(tid)

    rng = np.random.default_rng(seed)
    n_p = min(int(n_stage1_pass_tasks), len(all_pass_tids))
    n_f = min(int(n_stage1_fail_tasks), len(all_fail_tids))
    sel_pass_tids = [all_pass_tids[int(i)] for i in sorted(rng.choice(len(all_pass_tids), size=n_p, replace=False))]
    sel_fail_tids = [all_fail_tids[int(i)] for i in sorted(rng.choice(len(all_fail_tids), size=n_f, replace=False))]

    stage1_rows: list[dict] = []
    for tid in sel_pass_tids + sel_fail_tids:
        stage1_rows.extend(sorted(by_task[tid], key=lambda x: str(x["id"])))

    s1_tids = {str(r["task_id"]) for r in stage1_rows}
    s2_tids = {str(p["task_id"]) for p, _ in mixed_pairs}
    if s1_tids & s2_tids:
        raise AssertionError("Stage-1 and Stage-2 task sets must be strictly disjoint")
    return stage1_rows, mixed_pairs


def build_val_mixed_pairs(
    val_rows: Sequence[dict],
    max_pairs: int = 128,
    seed: int = 20261209,
) -> list[tuple[dict, dict]]:
    """Build deterministic within-task mixed (pos, neg) pairs from val split (zero step labels)."""
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in val_rows:
        by_task[str(r["task_id"])].append(r)

    pairs: list[tuple[dict, dict]] = []
    for tid in sorted(by_task.keys()):
        trs = sorted(by_task[tid], key=lambda x: str(x["id"]))
        pos_t = [r for r in trs if int(r["outcome_y"]) == 1]
        neg_t = [r for r in trs if int(r["outcome_y"]) == 0]
        if pos_t and neg_t:
            pairs.append((pos_t[0], neg_t[0]))

    if max_pairs > 0 and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed + 17)
        sel = sorted(rng.choice(len(pairs), size=max_pairs, replace=False).tolist())
        pairs = [pairs[int(i)] for i in sel]
    return pairs


def load_c004_eval_datasets(
    cfg: dict,
    smoke: bool,
    smoke_eval_n: int,
    actprm_val_max: int = 2000,
    seed: int = 20261208,
) -> dict[str, list[dict]]:
    """Load the 4 frozen C004 evaluation splits (exact match to gen_ab_sft_pilot)."""
    import json as _json

    def _read(path: Path) -> list[dict]:
        with path.open() as f:
            return [_json.loads(line) for line in f if line.strip()]

    by_id = {d["id"]: d["content"] for d in cfg["setup"]["dataset"]}
    actprm_rows = _read(Path(by_id["actprm_auto_outcome_k2_v1"]["splits_file"]))
    prm800k_rows = _read(Path(by_id["prm800k_auto_outcome_1500x8_v1"]["splits_file"]))
    pb_rows = _read(Path(by_id["processbench_v1"]["splits_file"]))

    val_rows = [r for r in actprm_rows if r["split"] == "val"]
    if not smoke and actprm_val_max > 0 and len(val_rows) > actprm_val_max:
        rng = np.random.default_rng(seed + 99)
        pos_v = [r for r in val_rows if int(r["outcome_y"]) == 1]
        neg_v = [r for r in val_rows if int(r["outcome_y"]) == 0]
        n_pos = min(len(pos_v), actprm_val_max // 2)
        n_neg = min(len(neg_v), actprm_val_max - n_pos)
        pos_sel = [pos_v[int(i)] for i in sorted(rng.choice(len(pos_v), size=n_pos, replace=False))]
        neg_sel = [neg_v[int(i)] for i in sorted(rng.choice(len(neg_v), size=n_neg, replace=False))]
        val_rows = pos_sel + neg_sel

    datasets = {
        "actprm_val": val_rows,
        "actprm_test": [r for r in actprm_rows if r["split"] == "test"],
        "prm800k_test": [r for r in prm800k_rows if r["split"] == "test"],
        "processbench_test": pb_rows,
    }
    if smoke:
        for name, rows in list(datasets.items()):
            if name == "processbench_test":
                chosen = []
                for sub in ("gsm8k", "math", "olympiadbench", "omnimath"):
                    s_err = [r for r in rows if r["subset"] == sub and r["has_error"]][:2]
                    s_cor = [r for r in rows if r["subset"] == sub and not r["has_error"]][:2]
                    chosen.extend(s_err + s_cor)
                datasets[name] = chosen
            else:
                pos = [r for r in rows if int(r["outcome_y"]) == 1][: smoke_eval_n // 2]
                neg = [r for r in rows if int(r["outcome_y"]) == 0 and int(r["first_error_step"]) >= 0][
                    : smoke_eval_n // 2
                ]
                datasets[name] = pos + neg
    return datasets


def build_actprm_arm_splits(
    train_rows: Sequence[dict],
    seed: int = 20261208,
) -> dict[str, tuple[list[dict], list[dict]]]:
    """Build deterministic (pos_rows, neg_rows) training lists for the 3 C004 arms.

    Arms:
        mixed_within_task: all passing and failing traces from mixed tasks (I_mix),
                           exact same task set for A and B (P_A(x) = P_B(x)).
        pooled_matched:    uniform random sample of len(mixed_pos) wins and len(mixed_neg)
                           losses across ALL train_mc traces regardless of task identity,
                           exact data/compute match to mixed_within_task.
        pooled_full:       all passing traces and all failing traces in train_mc.
    """
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    all_pos: list[dict] = []
    all_neg: list[dict] = []
    for r in train_rows:
        by_task[str(r["task_id"])].append(r)
        if int(r["outcome_y"]) == 1:
            all_pos.append(r)
        else:
            all_neg.append(r)

    mixed_pos: list[dict] = []
    mixed_neg: list[dict] = []
    for tid in sorted(by_task.keys()):
        trs = by_task[tid]
        pos_t = [r for r in trs if int(r["outcome_y"]) == 1]
        neg_t = [r for r in trs if int(r["outcome_y"]) == 0]
        if pos_t and neg_t:
            mixed_pos.extend(pos_t)
            mixed_neg.extend(neg_t)

    rng = np.random.default_rng(seed)
    n_pos = len(mixed_pos)
    n_neg = len(mixed_neg)
    pos_idx = rng.choice(len(all_pos), size=min(n_pos, len(all_pos)), replace=False)
    neg_idx = rng.choice(len(all_neg), size=min(n_neg, len(all_neg)), replace=False)
    pooled_matched_pos = [all_pos[int(i)] for i in sorted(pos_idx)]
    pooled_matched_neg = [all_neg[int(i)] for i in sorted(neg_idx)]

    return {
        "mixed_within_task": (mixed_pos, mixed_neg),
        "pooled_matched": (pooled_matched_pos, pooled_matched_neg),
        "pooled_full": (list(all_pos), list(all_neg)),
    }


# ==================== Bayes-Factor Calibration & Readouts ====================


@dataclass
class ValCalibrator:
    """2-parameter logistic calibration fit strictly on validation trajectory outcomes."""

    alpha_raw: float
    bias_raw: float
    alpha_tok: float
    bias_tok: float
    val_auroc_raw: float
    val_auroc_tok: float
    val_auroc_logp_a: float
    val_auroc_logp_b: float


def _fit_1d_logistic_positive(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit P(Y=1 | x) = sigmoid(alpha * x + b) with alpha > 0 by L2-regularized NLL."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    scale = float(np.std(x))
    if scale < 1e-8:
        p = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        return 1.0, float(math.log(p / (1.0 - p)))
    xn = x / scale

    def _loss(params: np.ndarray) -> float:
        log_a, b = float(params[0]), float(params[1])
        a = math.exp(np.clip(log_a, -12.0, 12.0))
        z = a * xn + b
        # Stable binary cross-entropy: log(1 + exp(z)) - y * z
        bce = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = 1e-4 * (log_a * log_a + b * b)
        return float(bce + reg)

    res = minimize(_loss, x0=np.array([0.0, 0.0]), method="BFGS")
    a_norm = math.exp(float(np.clip(res.x[0], -12.0, 12.0)))
    b_val = float(res.x[1])
    return float(a_norm / scale), b_val


def fit_val_calibrator(
    val_logp_a: Sequence[np.ndarray],
    val_logp_b: Sequence[np.ndarray],
    val_tok_lens: Sequence[np.ndarray],
    val_outcomes: Sequence[int],
) -> ValCalibrator:
    """Fit trajectory-level Bayes-factor calibration strictly on validation binary outcomes."""
    y = np.asarray(val_outcomes, dtype=np.int64)
    raw_totals = np.array([float(np.sum(a - b)) for a, b in zip(val_logp_a, val_logp_b)], dtype=np.float64)
    tok_totals = np.array(
        [
            float(np.sum((a - b) / np.maximum(1.0, l.astype(np.float64))))
            for a, b, l in zip(val_logp_a, val_logp_b, val_tok_lens)
        ],
        dtype=np.float64,
    )
    a_totals = np.array(
        [float(np.sum(a) / max(1.0, float(np.sum(l)))) for a, l in zip(val_logp_a, val_tok_lens)],
        dtype=np.float64,
    )
    b_totals = np.array(
        [float(np.sum(b) / max(1.0, float(np.sum(l)))) for b, l in zip(val_logp_b, val_tok_lens)],
        dtype=np.float64,
    )

    alpha_raw, bias_raw = _fit_1d_logistic_positive(raw_totals, y)
    alpha_tok, bias_tok = _fit_1d_logistic_positive(tok_totals, y)

    def _safe_auc(s: np.ndarray) -> float:
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, s))

    return ValCalibrator(
        alpha_raw=alpha_raw,
        bias_raw=bias_raw,
        alpha_tok=alpha_tok,
        bias_tok=bias_tok,
        val_auroc_raw=_safe_auc(raw_totals),
        val_auroc_tok=_safe_auc(tok_totals),
        val_auroc_logp_a=_safe_auc(a_totals),
        val_auroc_logp_b=_safe_auc(b_totals),
    )


def compute_all_readouts(
    logp_a: np.ndarray,
    logp_b: np.ndarray,
    step_tok_lens: np.ndarray,
    calibrator: ValCalibrator | None = None,
) -> dict[str, np.ndarray]:
    """Compute primary readout and diagnostics (higher = more suspicious step).

    Primary (locked a priori):
        prob_drop          V_{t-1} - V_t with V_t = sigmoid(sum_{u<=t} (logp_a[u] - logp_b[u])), V_{-1} = 0.5
    Diagnostics:
        prob_drop_cal      same using val-calibrated sigmoid(alpha_raw * L_t + bias_raw)
        prob_drop_tok_cal  same using per-token cumulative sum with (alpha_tok, bias_tok)
        neg_llr            -(logp_a[t] - logp_b[t])
        neg_llr_per_tok    -(logp_a[t] - logp_b[t]) / max(1, |s_t|)
        changepoint_llr    prefix_sum(bar_l[:t]) - suffix_sum(bar_l[t:]) (zero pre-error reference)
        neg_logp_a         -logp_a[t] (single-adapter perplexity ablation)
        neg_logp_a_per_tok -logp_a[t] / max(1, |s_t|)
        neg_logp_b         -logp_b[t]
        neg_logp_b_per_tok -logp_b[t] / max(1, |s_t|)
    """
    a = np.asarray(logp_a, dtype=np.float64)
    b = np.asarray(logp_b, dtype=np.float64)
    lens = np.maximum(1.0, np.asarray(step_tok_lens, dtype=np.float64))

    llr = a - b
    llr_tok = llr / lens
    cum_llr = np.cumsum(llr)
    cum_llr_tok = np.cumsum(llr_tok)

    # Primary: uncalibrated sigmoid probability drop (prior logit 0 -> V_{-1} = 0.5)
    v_raw = expit(cum_llr)
    v_prev = np.concatenate(([0.5], v_raw[:-1]))
    prob_drop = v_prev - v_raw

    # Calibrated probability drops
    if calibrator is not None:
        v_cal = expit(calibrator.alpha_raw * cum_llr + calibrator.bias_raw)
        v_cal_prev = np.concatenate(([float(expit(calibrator.bias_raw))], v_cal[:-1]))
        prob_drop_cal = v_cal_prev - v_cal

        v_tok_cal = expit(calibrator.alpha_tok * cum_llr_tok + calibrator.bias_tok)
        v_tok_prev = np.concatenate(([float(expit(calibrator.bias_tok))], v_tok_cal[:-1]))
        prob_drop_tok_cal = v_tok_prev - v_tok_cal
    else:
        prob_drop_cal = prob_drop.copy()
        v_tok = expit(cum_llr_tok)
        prob_drop_tok_cal = np.concatenate(([0.5], v_tok[:-1])) - v_tok

    # Zero-reference two-regime change-point on per-token llr:
    # score(t) = sum_{u < t} llr_tok[u] - sum_{u >= t} llr_tok[u]
    total_tok = float(cum_llr_tok[-1]) if len(cum_llr_tok) > 0 else 0.0
    prefix_before = np.concatenate(([0.0], cum_llr_tok[:-1]))
    suffix_from = total_tok - prefix_before
    changepoint_llr = prefix_before - suffix_from

    return {
        "prob_drop": prob_drop,
        "prob_drop_cal": prob_drop_cal,
        "prob_drop_tok_cal": prob_drop_tok_cal,
        "neg_llr": -llr,
        "neg_llr_per_tok": -llr_tok,
        "changepoint_llr": changepoint_llr,
        "neg_logp_a": -a,
        "neg_logp_a_per_tok": -a / lens,
        "neg_logp_b": -b,
        "neg_logp_b_per_tok": -b / lens,
    }
