"""Zero-shot judge of the first error step: prompts, candidate scoring, and the cut of generated thinking.

Inputs
    a problem and its numbered steps as text; a causal language model and its tokenizer
Outputs
    trace_text(...)            the trace in the format of the embedding runs
    candidate_logprobs(...)    direct mode: log-probability of each step number as the continuation of the answer
    cut_thinking(...)          reasoning mode: the generated thinking tokens, and whether the model closed its thinking
"""

from __future__ import annotations

import numpy as np
import torch


def trace_text(prompt: str, steps: list[str]) -> str:
    return f"Problem:\n{prompt}\n\n" + "".join(f"Step {k}:\n{s}\n\n" for k, s in enumerate(steps, start=1))


def chat_ids(tok, user_message: str, enable_thinking: bool, answer_prefix: str = "") -> list[int]:
    text = tok.apply_chat_template(
        [{"role": "user", "content": user_message}], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    return tok.encode(text + answer_prefix, add_special_tokens=False)


@torch.no_grad()
def candidate_logprobs(
    model, prefix_ids: list[int], candidates: list[list[int]], pad_id: int, tokens_per_forward: int, not_next: list[int] | None = None
) -> np.ndarray:
    """log P(candidate | prefix) for each candidate token list: the sum of its tokens' log-probabilities.

    With not_next, adds the log-probability that the token after the candidate is none of those ids. For a number
    and the digit tokens this is the probability that the number ends there, so "1" is not credited with "12".
    """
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
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        for b, c in enumerate(chunk):
            # the logits at position p predict the token at p + 1
            lp = torch.log_softmax(logits[b, n_pre - 1 : n_pre - 1 + len(c)].float(), dim=-1)
            out[a + b] = float(lp[torch.arange(len(c)), torch.tensor(c, device=lp.device)].sum())
            if not_next:
                after = torch.softmax(logits[b, n_pre - 1 + len(c)].float(), dim=-1)
                out[a + b] += float(torch.log1p(-after[torch.tensor(not_next, device=after.device)].sum().clamp(max=1 - 1e-6)))
    return out


def cut_thinking(generated: list[int], think_end_id: int, stop_ids: set[int]) -> tuple[list[int], bool]:
    """Tokens before the first closing think tag or stop token, and whether that first one was the closing tag."""
    for n, t in enumerate(generated):
        if t == think_end_id:
            return generated[:n], True
        if t in stop_ids:
            return generated[:n], False
    return generated, False
