"""Shared LLM judge and sibling-comparator utilities with KV-cached candidate scoring.

Inputs
    problem text, numbered step lists (failed trace and optional same-task passing sibling),
    a HuggingFace causal language model and tokenizer
Outputs
    trace_text(...)             single-trace text format matching qwen3_8b_frozen_v1
    steps_block(...)            numbered "Step k:\n...\n\n" block
    format_single_message(...)  single-trace prompt (K=1 control)
    format_sibling_message(...) same-task sibling-contrastive prompt (K>1, no gold-answer text)
    chat_ids(...)               tokenized chat prompt + optional assistant prefix
    candidate_logprobs(...)     exact naive candidate log-probabilities (reference)
    candidate_logprobs_kv(...)  KV-cached candidate log-probabilities (numerically equivalent, ~10-20x faster)
    cut_thinking(...)           split generated thinking before </think> or stop token
"""

from __future__ import annotations

import copy

import numpy as np
import torch


def steps_block(steps: list[str]) -> str:
    return "".join(f"Step {k}:\n{s}\n\n" for k, s in enumerate(steps, start=1))


def prose_block(steps: list[str]) -> str:
    """Format a passing sibling solution as unnumbered prose (avoids dual Step-k indexing)."""
    return "\n\n".join(s.strip() for s in steps if s.strip())


def trace_text(prompt: str, steps: list[str]) -> str:
    return f"Problem:\n{prompt}\n\n" + steps_block(steps)


def format_single_message(template: str, prompt: str, fail_steps: list[str]) -> str:
    return template.format(trace=trace_text(prompt, fail_steps))


def format_sibling_message(template: str, prompt: str, ref_steps: list[str], fail_steps: list[str]) -> str:
    return template.format(
        prompt=prompt,
        ref_steps=steps_block(ref_steps),
        ref_prose=prose_block(ref_steps),
        ref_last_step=ref_steps[-1].strip() if ref_steps else "",
        fail_steps=steps_block(fail_steps),
    )


def chat_ids(tok, user_message: str, enable_thinking: bool, answer_prefix: str = "") -> list[int]:
    text = tok.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tok.encode(text + answer_prefix, add_special_tokens=False)


def chat_messages_ids(
    tok,
    messages: list[dict[str, str]],
    enable_thinking: bool,
    answer_prefix: str = "",
) -> list[int]:
    """Tokenize a multi-turn chat message list with generation prompt and optional assistant prefix."""
    text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tok.encode(text + answer_prefix, add_special_tokens=False)


@torch.no_grad()
def candidate_logprobs(
    model,
    prefix_ids: list[int],
    candidates: list[list[int]],
    pad_id: int,
    tokens_per_forward: int,
    not_next: list[int] | None = None,
) -> np.ndarray:
    """Reference implementation: log P(candidate | prefix) without KV reuse."""
    device = next(model.parameters()).device
    n_pre = len(prefix_ids)
    width = n_pre + max(len(c) for c in candidates)
    per_forward = max(1, tokens_per_forward // width)
    out = np.zeros(len(candidates), dtype=np.float64)
    for a in range(0, len(candidates), per_forward):
        chunk = candidates[a : a + per_forward]
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for b, c in enumerate(chunk):
            ids[b, : n_pre + len(c)] = torch.tensor(prefix_ids + c)
            mask[b, : n_pre + len(c)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits
        for b, c in enumerate(chunk):
            lp = torch.log_softmax(logits[b, n_pre - 1 : n_pre - 1 + len(c)].float(), dim=-1)
            out[a + b] = float(lp[torch.arange(len(c)), torch.tensor(c, device=lp.device)].sum())
            if not_next:
                after = torch.softmax(logits[b, n_pre - 1 + len(c)].float(), dim=-1)
                out[a + b] += float(torch.log1p(-after[torch.tensor(not_next, device=after.device)].sum().clamp(max=1 - 1e-6)))
    return out


def _crop_cache(past_key_values, target_len: int, added_len: int):
    """Restore a DynamicCache (or legacy tuple cache) back to target_len tokens."""
    if hasattr(past_key_values, "crop"):
        # transformers >=5.x uses negative integers to remove `added_len` trailing tokens
        try:
            past_key_values.crop(-added_len)
        except ValueError:
            past_key_values.crop(target_len)
        return past_key_values
    return tuple(tuple(t[:, :, :target_len, :] for t in layer) for layer in past_key_values)


@torch.no_grad()
def candidate_logprobs_kv(
    model,
    prefix_ids: list[int],
    candidates: list[list[int]],
    not_next: list[int] | None = None,
) -> np.ndarray:
    """KV-cached log P(candidate | prefix): prefills prefix_ids ONCE, then scores each 1-3 token candidate."""
    device = next(model.parameters()).device
    n_pre = len(prefix_ids)
    pre = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    pre_out = model(input_ids=pre, use_cache=True)
    first_lp = torch.log_softmax(pre_out.logits[0, -1].float(), dim=-1)
    cache = pre_out.past_key_values
    not_next_t = torch.tensor(not_next, dtype=torch.long, device=device) if not_next else None

    out = np.zeros(len(candidates), dtype=np.float64)
    for idx, c in enumerate(candidates):
        if len(c) == 0:
            raise ValueError("empty candidate token list")
        score = float(first_lp[c[0]].item())
        need_tail = (len(c) > 1) or (not_next_t is not None)
        if need_tail:
            # Feed the candidate tokens starting at position n_pre using the cached prefix KV
            cand_t = torch.tensor([c], dtype=torch.long, device=device)
            pos_ids = torch.arange(n_pre, n_pre + len(c), dtype=torch.long, device=device).unsqueeze(0)
            attn = torch.ones((1, n_pre + len(c)), dtype=torch.long, device=device)
            tail_out = model(
                input_ids=cand_t,
                attention_mask=attn,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
            tail_logits = tail_out.logits[0].float()  # [len(c), vocab]
            # tail_logits[j] predicts the token AFTER c[j]
            for j in range(len(c) - 1):
                lp_j = torch.log_softmax(tail_logits[j], dim=-1)
                score += float(lp_j[c[j + 1]].item())
            if not_next_t is not None:
                after = torch.softmax(tail_logits[-1], dim=-1)
                score += float(torch.log1p(-after[not_next_t].sum().clamp(max=1 - 1e-6)).item())
            cache = _crop_cache(tail_out.past_key_values, n_pre, len(c))
        out[idx] = score
    return out


@torch.no_grad()
def candidate_logprobs_kv_clone(
    model,
    prefix_ids: list[int],
    candidates: list[list[int]],
    not_next: list[int] | None = None,
    apply_not_next: list[bool] | None = None,
) -> np.ndarray:
    """KV/recurrent-state-safe candidate log P(candidate | prefix) via prefix cache cloning.

    Prefills prefix_ids ONCE and deep-copies the resulting cache per multi-token candidate so
    hybrid linear-attention / recurrent-state caches (e.g., Qwen3.5 GatedDeltaNet) are never
    mutated across candidates.
    """
    device = next(model.parameters()).device
    n_pre = len(prefix_ids)
    pre = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    pre_out = model(input_ids=pre, use_cache=True)
    first_lp = torch.log_softmax(pre_out.logits[0, -1].float(), dim=-1)
    base_cache = pre_out.past_key_values
    not_next_t = torch.tensor(not_next, dtype=torch.long, device=device) if not_next else None

    out = np.zeros(len(candidates), dtype=np.float64)
    for idx, c in enumerate(candidates):
        if len(c) == 0:
            raise ValueError("empty candidate token list")
        score = float(first_lp[c[0]].item())
        use_nn = (not_next_t is not None) and (apply_not_next is None or bool(apply_not_next[idx]))
        need_tail = (len(c) > 1) or use_nn
        if need_tail:
            cand_cache = copy.deepcopy(base_cache)
            last_logits = None
            for j, tok_id in enumerate(c):
                # Feed 1 token at a time (seq_len=1) so hybrid linear-attention/conv caches
                # (e.g., Qwen3.5 GatedDeltaNet) take their exact single-token decode path.
                cand_t = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                pos_ids = torch.tensor([[n_pre + j]], dtype=torch.long, device=device)
                attn = torch.ones((1, n_pre + j + 1), dtype=torch.long, device=device)
                step_out = model(
                    input_ids=cand_t,
                    attention_mask=attn,
                    position_ids=pos_ids,
                    past_key_values=cand_cache,
                    use_cache=True,
                )
                cand_cache = step_out.past_key_values
                last_logits = step_out.logits[0, -1].float()
                if j < len(c) - 1:
                    lp_j = torch.log_softmax(last_logits, dim=-1)
                    score += float(lp_j[c[j + 1]].item())
            if use_nn and not_next_t is not None and last_logits is not None:
                after = torch.softmax(last_logits, dim=-1)
                score += float(torch.log1p(-after[not_next_t].sum().clamp(max=1 - 1e-6)).item())
        out[idx] = score
    return out


def cut_thinking(generated: list[int], think_end_id: int, stop_ids: set[int]) -> tuple[list[int], bool]:
    """Tokens before the first closing think tag or stop token, and whether that first one was the closing tag."""
    for n, t in enumerate(generated):
        if t == think_end_id:
            return generated[:n], True
        if t in stop_ids:
            return generated[:n], False
    return generated, False
