#!/usr/bin/env python3
"""Minimal 1-GPU synthetic PyTorch training loop used as the built-in fallback.

Keeps an idle reserved GPU actively utilized with zero dataset downloads,
zero repo dependencies, and zero disk writes. Exits cleanly on SIGTERM.
"""
import os
import signal
import sys
import torch
import torch.nn as nn


def main():
    stop = {'flag': False}

    def handle_sig(_signum, _frame):
        stop['flag'] = True

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    if not torch.cuda.is_available():
        print('fallback_train.py: CUDA not available', file=sys.stderr)
        return 1

    device = torch.device('cuda:0')
    d_model = int(os.environ.get('FALLBACK_DIM', '1024'))
    n_layers = int(os.environ.get('FALLBACK_LAYERS', '6'))
    batch_size = int(os.environ.get('FALLBACK_BATCH', '32'))
    seq_len = int(os.environ.get('FALLBACK_SEQ_LEN', '512'))

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=max(1, d_model // 64),
        dim_feedforward=d_model * 4,
        batch_first=True,
        norm_first=True,
    )
    model = nn.Sequential(
        nn.TransformerEncoder(layer, num_layers=n_layers),
        nn.Linear(d_model, d_model),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(not use_bf16))

    x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=amp_dtype)
    target = torch.randn(batch_size, seq_len, d_model, device=device, dtype=amp_dtype)

    while not stop['flag']:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=amp_dtype):
            out = model(x)
            loss = ((out - target) ** 2).mean()
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        # Periodically refresh synthetic inputs without allocating extra persistent buffers.
        x.normal_()
        target.normal_()

    return 0


if __name__ == '__main__':
    sys.exit(main())
