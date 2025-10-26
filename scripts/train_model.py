#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPT Model Training for Afrikaans Next-Word Prediction
======================================================

Author: Louis Wilkinson (25948873)
BDatSci Research Project 2025

This script trains a GPT model (6 layers, 8 heads, block size 32, embedding 256)
for Afrikaans next-word prediction using a custom ByteLevel BPE tokeniser.

Features:
- Architecture: layers=6, heads=8, block_size=32, emb=256, dropout=0.1
- Mixed precision training (AMP), gradient accumulation, gradient clipping
- Cosine learning rate schedule with warmup
- Early stopping with best-model checkpointing
- Per-epoch metrics logging (train_loss, val_loss, val_ppl)

This script used a GTX 1660 Ti (6GB)

Usage:
    python train_model.py --tokeniser tokeniser.json --train-file train.txt --val-file val.txt
"""

import os
import time
import math
import csv
import re
import json
import torch
from dataclasses import dataclass
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from tokenizers import Tokenizer

SEED = 1337
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

TOKENISER_JSON = "../model/tokeniser.json"
TRAIN_PATH = "../data/train.txt"
VAL_PATH   = "../data/validation.txt"
OUT_DIR    = "../model"
os.makedirs(OUT_DIR, exist_ok=True)

@dataclass
class GPTConfig:
    block_size: int = 32
    vocab_size: int = 12000
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        head_size = C // self.n_head
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / head_size**0.5)
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.c_proj(self.dropout(self.gelu(self.c_fc(x))))

class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h   = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f= nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.size()
        assert T <= self.config.block_size
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos).unsqueeze(0)
        x = self.transformer.drop(x)
        for blk in self.transformer.h:
            x = blk(x)
        x = self.transformer.ln_f(x)
        return self.lm_head(x)

    def configure_optimizers(self, weight_decay=0.01, lr=3e-4, betas=(0.9, 0.95)):
        decay, nodecay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.endswith(".bias") or "ln_" in n or "wpe" in n or "wte" in n:
                nodecay.append(p)
            else:
                decay.append(p)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay},
             {"params": nodecay, "weight_decay": 0.0}],
            lr=lr, betas=betas
        )

class HFTokenizerWrapper:
    def __init__(self, json_path: str):
        self.tokenizer = Tokenizer.from_file(json_path)

    def encode(self, text: str):
        enc = self.tokenizer.encode(text)
        return _EncodeResult(enc.ids)

    def decode(self, ids_list):
        return self.tokenizer.decode(ids_list)

    def encode_ids(self, text: str):
        return self.tokenizer.encode(text).ids

    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

class _EncodeResult:
    def __init__(self, ids):
        self.ids = ids

class TokenDataset(Dataset):
    def __init__(self, text, tokenizer, block_size=32):
        # text is already cleaned + placeholders; no extra masking here
        ids = tokenizer.encode_ids(text)
        self.block_size = block_size
        self.tokens = torch.tensor(ids, dtype=torch.uint16)

    def __len__(self):
        return max(0, self.tokens.size(0) - self.block_size - 1)

    def __getitem__(self, idx):
        s = idx
        e = idx + self.block_size + 1
        chunk = self.tokens[s:e]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

@torch.no_grad()
def evaluate_loss(model, loader, device, amp_dtype=torch.float16):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).long()
            y = y.to(device, non_blocking=True).long()
            with torch.amp.autocast('cuda', enabled=(device.type=="cuda"), dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            total_loss += loss.item()
            total_tokens += y.numel()
    model.train()
    return total_loss / max(1, total_tokens)

def ppl(loss_value): return math.exp(loss_value)

def load_text(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def save_csv(rows, path):
    header = ["step", "train_loss", "val_loss", "val_ppl", "lr"]
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerows(rows)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Tokenizer
    tok = HFTokenizerWrapper(TOKENISER_JSON)
    vocab_size = tok.vocab_size()
    print(f"Vocab size: {vocab_size}")

    # Data
    train_txt = load_text(TRAIN_PATH)
    val_txt   = load_text(VAL_PATH)
    block_size = 32

    train_ds = TokenDataset(train_txt, tok, block_size=block_size)
    val_ds   = TokenDataset(val_txt,   tok, block_size=block_size)

    # Batching — tuned for 1660 Ti; adjust if OOM or too small
    batch_size = 768
    grad_accum_steps = 2
    num_workers = 4
    pin_memory = True

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory,
                              drop_last=False)

    # Model
    cfg = GPTConfig(block_size=block_size, vocab_size=vocab_size,
                    n_layer=6, n_head=8, n_embd=256, dropout=0.1)
    model = GPT(cfg).to(device)

    max_steps     = 200_000        # total optimiser updates target (not epochs)
    eval_every    = 2_000          # run validation this often (in optimiser steps)
    save_every    = 2_000          # save rolling checkpoint this often
    patience_evals = 8             # early stop if no val improvement for this many evals
    ckpt_dir      = "./checkpoints"  # where to save
    os.makedirs(ckpt_dir, exist_ok=True)
    csv_log_path  = os.path.join(ckpt_dir, "training_curve.csv")

    # learning-rate schedule (warmup -> cosine -> floor)
    base_lr = 3e-4
    min_lr  = 3e-5
    warmup_ratio = 0.05
    clip_grad = 1.0

    # Optim/schedule
    optimizer = model.configure_optimizers(lr=base_lr)

    warmup_steps = max(1000, int(max_steps * warmup_ratio))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        # cosine from 1.0 down to min_lr/base_lr over [warmup_steps, max_steps]
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        c = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
        return (min_lr / base_lr) + (1 - (min_lr / base_lr)) * c

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    # AMP
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=="cuda"))
    amp_dtype = torch.float16  # bfloat16 isn't supported on 1660 Ti

    global_step = 0
    best_val = float("inf")
    best_step = -1
    since_improve = 0
    log_rows = []
    epoch = 1 

    # Optional resume support
    resume_path = os.path.join(ckpt_dir, "best_model.pt")
    if os.path.exists(resume_path):
        print(f"Resuming from {resume_path}")
        ck = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck["scaler_state"])
        global_step = ck.get("step", 0)
        best_val = ck.get("val_loss", float("inf"))
        best_step = global_step

    optimizer.zero_grad(set_to_none=True)

    while global_step < max_steps:
        t0 = time.time()
        running_loss, running_tokens = 0.0, 0

        for it, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True).long()
            y = y.to(device, non_blocking=True).long()

            with torch.amp.autocast('cuda', enabled=(device.type=="cuda"), dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (it + 1) % grad_accum_steps == 0:
                if clip_grad is not None and clip_grad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                scheduler.step()
                global_step += 1

                # heartbeat (optional)
                if global_step % 500 == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    print(f"step {global_step}/{max_steps} loss {loss.item()*grad_accum_steps:.4f} lr {lr_now:.6f}")

                # --- rolling checkpoint every save_every steps ---
                if (global_step > 0) and (global_step % save_every == 0):
                    ck = os.path.join(ckpt_dir, f"step{global_step:06d}.pt")
                    torch.save({
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": scaler.state_dict(),
                        "step": global_step,
                        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else None,
                    }, ck)
                    print(f"  ↳ saved {ck}")

                # --- periodic validation ---
                if (global_step > 0) and (global_step % eval_every == 0):
                    train_loss = running_loss / max(1, running_tokens) if running_tokens > 0 else float("nan")
                    val_loss = evaluate_loss(model, val_loader, device, amp_dtype=amp_dtype)
                    val_ppl  = math.exp(val_loss)
                    lr_now   = optimizer.param_groups[0]["lr"]
                    elapsed  = time.time() - t0

                    print(f"[Eval @ step {global_step}] "
                          f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                          f"val_ppl={val_ppl:.2f} time={elapsed:.1f}s lr={lr_now:.6f}")

                    log_rows.append([global_step, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val_ppl:.4f}", f"{lr_now:.8f}"])
                    save_csv(log_rows, csv_log_path)
                    log_rows = []  # flush window

                    # best model + early stopping
                    if val_loss < best_val - 1e-6:  # tiny margin to avoid float noise
                        best_val = val_loss
                        best_step = global_step
                        since_improve = 0
                        best_path = os.path.join(ckpt_dir, "best_model.pt")
                        torch.save({
                            "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "scheduler_state": scheduler.state_dict(),
                            "scaler_state": scaler.state_dict(),
                            "step": global_step,
                            "val_loss": val_loss,
                            "config": cfg.__dict__ if hasattr(cfg, "__dict__") else None,
                        }, best_path)
                        print(f"  ↳ new best @ step {global_step} (val={val_loss:.4f}); saved {best_path}")
                    else:
                        since_improve += 1
                        if since_improve >= patience_evals:
                            print(f"Early stopping at step {global_step} "
                                  f"(best step {best_step}, best val {best_val:.4f})")
                            global_step = max_steps  # exit outer loop
                            break

                    # reset running window after each eval block
                    running_loss, running_tokens = 0.0, 0
                    t0 = time.time()

                # stop if we hit max_steps
                if global_step >= max_steps:
                    break

            # accumulate running stats every micro-step
            running_loss += loss.item() * y.numel() * grad_accum_steps
            running_tokens += y.numel()

        epoch += 1  # purely informational

    print(f"Done. Best @ step {best_step} with val_loss={best_val:.4f}. "
          f"Curve saved to {csv_log_path}")


if __name__ == "__main__":
    main()
