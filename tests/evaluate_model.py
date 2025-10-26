#!/usr/bin/env python3
"""
Model Evaluation Script for Afrikaans NWP
==========================================

Author: Louis Wilkinson (25948873)
BDatSci Research Project 2025

Evaluate the Afrikaans next-word prediction GPT model on test suites.

Metrics:
- KSS (Keystroke Savings): Percentage of keystrokes saved
- MRR@3 (Mean Reciprocal Rank): Average of 1/rank for correct predictions
- RWKS@3 (Rank-Weighted Keystroke Savings): Combines rank and keystrokes saved

Prediction Strategy:
- Token-aware prediction using m-1 tokens for context
- Handles special tokens (<NAME>, <URL>, <EMAIL>, <PHONE>, <NUM>, <EMOJI>)
- k=50 predictions for token-based fallback

Usage:
    python evaluate_model.py --tokeniser ../model/tokeniser.json --checkpoint ../model/Afrikaans_NWP_GPT.pt
"""

import argparse, json, re, string, sys, time, unicodedata, os
from collections import defaultdict
from pathlib import Path
import torch
from dataclasses import dataclass
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from text_cleaner import AfrikaansTextCleaner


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


class HFTokenizerWrapper:
    def __init__(self, json_path: str):
        self.tokenizer = Tokenizer.from_file(json_path)
    def encode_ids(self, text: str):
        return self.tokenizer.encode(text).ids
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()
    def decode(self, ids):
        return self.tokenizer.decode(ids)

_SP_TOKENS = ("Ġ", "▁")
RE_MULTI_PUNCT = re.compile(r"[!?.]{2,}$")
RE_CONTROL     = re.compile(r"[\u0000-\u001F\u007F-\u009F]")
RE_TRAIL_PUNCT = re.compile(rf"[{re.escape(string.punctuation)}]+$")

SPECIAL_TOKENS = {"<NUM>", "<NAME>", "<URL>", "<EMAIL>", "<PHONE>", "<EMOJI>"}

def _is_special_token(word: str) -> bool:
    """Check if a word is a special token that should be treated atomically."""
    if word.strip() in SPECIAL_TOKENS:
        return True

    word_stripped = word.strip()
    while word_stripped and word_stripped[-1] in string.punctuation and word_stripped[-1] not in '<>':
        word_stripped = word_stripped[:-1]

    return word_stripped in SPECIAL_TOKENS

def _repair(s: str) -> str:
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s.encode("latin-1", "ignore").decode("utf-8", "ignore")

def _clean(p: str, *, lead=False) -> str:
    for t in _SP_TOKENS:
        p = p.replace(t, " ")
    p = (" " + p.lstrip()) if lead else p.lstrip()
    p = RE_CONTROL.sub("", _repair(p).replace("�", ""))
    return unicodedata.normalize("NFC", p)

def _strip_outer_punct(s: str) -> str:
    """Remove surrounding whitespace *and* punctuation.
    Handles cases like "word ." → "word" and "(hello)" → "hello".
    Special tokens like <NAME> preserve their angle brackets.
    """
    s = s.strip()

    if s in SPECIAL_TOKENS:
        return s

    s = re.sub(rf"^[\s{re.escape(string.punctuation)}]+", "", s)
    s = re.sub(rf"[\s{re.escape(string.punctuation)}]+$", "", s)
    return s

def _fold(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", s.lower())
                   if unicodedata.category(ch) != "Mn")

def _canon(s: str) -> str:
    return _fold(_strip_outer_punct(s))

def _trailing_punct(s: str) -> str:
    m = RE_TRAIL_PUNCT.search(s)
    return m.group(0) if m else ""

def load_sentence_starters(path: str = "sentence_starters_top100.txt") -> list:
    """Load sentence starters for cold start predictions."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            starters = [line.strip() for line in f if line.strip()]
        return starters
    except FileNotFoundError:
        print(f"Warning: {path} not found, cold start fallback disabled")
        return []

class Logger:
    def __init__(self, verbose: bool):
        self.verbose = verbose
    def __call__(self, *a, **kw):
        if self.verbose:
            print(*a, **kw)

class Predictor:
    def __init__(self, model, tok, *, block=32, delay=0.0, device=None):
        self.tk, self.B, self.delay = tok, block, delay
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.eval().to(self.device)
        self.encode = lambda s: self.tk.encode_ids(s)[-self.B:]

    @torch.no_grad()
    def _fw(self, ids):
        if not ids:
            return None
        t = torch.tensor([ids[-self.B:]], device=self.device)
        return torch.softmax(self.model(t)[0, -1, :], dim=-1)

    @torch.no_grad()
    def suggest_current(self, txt: str, k=3):
        ids = self.encode(txt.rstrip("\n"))
        p = self._fw(ids)
        if p is None:
            return []
        partial = txt.rstrip().split()[-1] if txt.strip() else ""
        out = []
        for idx in p.topk(60).indices:
            first = self.tk.decode([idx.item()])
            if first.startswith((" ", "\n", *_SP_TOKENS)):
                continue
            toks, cur = [idx.item()], ids + [idx.item()]
            for _ in range(4):
                nxt = self._fw(cur)
                if nxt is None:
                    break
                nxt_idx = nxt.topk(1).indices.item()
                if self.tk.decode([nxt_idx]).startswith((" ", "\n", *_SP_TOKENS)):
                    break
                toks.append(nxt_idx); cur.append(nxt_idx)
            piece = _clean(self.tk.decode(toks)).replace(" ", "")
            if not piece or piece.lower() == partial.lower() or RE_MULTI_PUNCT.search(piece):
                continue
            cand = partial + piece
            if cand not in out:
                out.append(cand)
            if len(out) == k:
                break
        time.sleep(self.delay)
        return out

    @torch.no_grad()
    def suggest_next(self, txt: str, k=3):
        ids = self.encode(txt.rstrip())
        p = self._fw(ids)
        if p is None:
            return []
        out = []
        for idx in p.topk(60).indices:
            first = self.tk.decode([idx.item()])
            if not first.startswith((" ", "\n", *_SP_TOKENS)):
                continue
            toks, cur = [idx.item()], ids + [idx.item()]
            for _ in range(4):
                nxt = self._fw(cur)
                nxt_idx = nxt.topk(1).indices.item()
                if self.tk.decode([nxt_idx]).startswith((" ", "\n", *_SP_TOKENS)):
                    break
                toks.append(nxt_idx); cur.append(nxt_idx)
            word = _clean(self.tk.decode(toks), lead=True)
            if not word.strip() or RE_MULTI_PUNCT.search(word):
                continue
            if word not in out:
                out.append(word)
            if len(out) == k:
                break
        time.sleep(self.delay)
        return out


def eval_sentence(sent: str, P: Predictor, k: int, log: Logger, sentence_starters: list = None):
    words = sent.strip().split()
    if not words:
        log("WARNING: Empty sentence after splitting")
        return dict(keys_normal=0, keys_used=0, rr_sum=0.0, rwks_sum=0.0, events=0)

    Ls    = [len(_strip_outer_punct(w)) for w in words]
    baseline = sum(Ls)

    if baseline == 0:
        log("WARNING: Baseline is 0 (all words have no core characters)")
        return dict(keys_normal=1, keys_used=1, rr_sum=0.0, rwks_sum=0.0, events=1)

    keys_used = rr_sum = rwks_sum = events = 0
    ctx = ""

    for i, (gold_raw, L) in enumerate(zip(words, Ls)):
        gold_core = _strip_outer_punct(gold_raw)
        gold_punc = _trailing_punct(gold_raw)
        log(f"\n→ Word {i+1}/{len(words)}: '{gold_raw}' (ctx len={len(ctx)})")

        # Skip special tokens entirely from all metrics
        if _is_special_token(gold_raw):
            log(f"Special token '{gold_raw}' - skipping from all metrics")
            ctx += gold_raw + (" " if i < len(words) - 1 else "")
            continue

        # Skip words that have no core characters (like standalone punctuation)
        if L == 0:
            log(f"Skipping word '{gold_raw}' - no core characters")
            ctx += gold_raw + (" " if i < len(words) - 1 else "")
            continue

        # Store context before this word (for hybrid predictions during typing)
        ctx_before_word = ctx or " "

        # Cache for predictions during this word (to avoid redundant model calls)
        prediction_cache = {}

        # t = 0 podium (with cold start handling)
        podium0 = [s.strip() for s in P.suggest_next(ctx_before_word, k=k)]

        # # commented out for fair comparison
        # # Cold start: if no predictions and we have sentence starters, use them
        # if not podium0 and sentence_starters:
        #     podium0 = sentence_starters[:k]
        #     log(f"suggest_next -> [] (cold start, using sentence_starters: {podium0})")
        # else:
        #     log("suggest_next ->", podium0)
        log("suggest_next ->", podium0)

        # Cache the clean context predictions
        clean_predictions_cache = P.suggest_next(ctx_before_word, k=100)

        # ----- MRR ----------------------------------------------------
        try:
            r0 = podium0.index(next(s for s in podium0 if _canon(s) == _canon(gold_raw))) + 1
            rr = 1 / r0
        except StopIteration:
            r0, rr = None, 0.0
        rr_sum += rr; events += 1; log(f"RR contrib : {rr:.3f}")

        found_rwks = False; t_first = 0; r_first = r0
        if r0 and r0 <= 3:
            keys_used += 1; found_rwks = True; ctx += gold_core
            log(f"ACCEPT rank {r0} (1 key)")
        else:
            typed = ""
            for pos, ch in enumerate(gold_core, 1):
                typed += ch; keys_used += 1; ctx += ch

                # SIMPLIFIED TOKEN-BASED PREDICTION STRATEGY (CORRECTED):
                # 1. Use cached clean context predictions
                clean_predictions = clean_predictions_cache

                # 2. Filter to those starting with what's been typed
                log(f"  type '{ch}' -> filtering for words starting with '{typed}' (canon: '{_canon(typed)}')")
                log(f"  type '{ch}' -> clean_predictions (first 10): {[p.strip() for p in clean_predictions[:10]]}")
                filtered = [p.strip() for p in clean_predictions
                           if _canon(p).startswith(_canon(typed))]
                log(f"  type '{ch}' -> filtered from clean context: {filtered[:k]}")

                # 3. Token-based fallback using m-1 tokens (CORRECTED VERSION)
                new_filtered = []  # Initialize
                if len(filtered) < k:
                    typed_tokens = P.encode(typed)
                    num_tokens = len(typed_tokens)

                    if num_tokens == 1:
                        # m=1: Use clean context (m-1 = 0 tokens)
                        # Already have predictions from clean_predictions_cache
                        # Already filtered above -> no new matches possible
                        log(f"  type '{ch}' -> m=1, clean context already filtered, skipping token-based fallback")
                        # new_filtered remains []
                    else:
                        # m>1: Use first m-1 tokens
                        prefix_tokens = typed_tokens[:num_tokens-1]
                        token_prefix = P.tk.decode(prefix_tokens)
                        token_prefix_clean = _clean(token_prefix).replace(" ", "")

                        log(f"  type '{ch}' -> m={num_tokens}, using first {num_tokens-1} tokens: '{token_prefix_clean}'")

                        # Build context with m-1 tokens
                        if ctx_before_word.strip():
                            token_ctx = ctx_before_word.rstrip() + " " + token_prefix_clean
                        else:
                            token_ctx = token_prefix_clean

                        # Check cache first, otherwise predict and cache
                        cache_key = (token_ctx, num_tokens-1)
                        if cache_key in prediction_cache:
                            token_predictions = prediction_cache[cache_key]
                            log(f"  type '{ch}' -> using cached predictions for {num_tokens-1} tokens")
                        else:
                            token_predictions = P.suggest_current(token_ctx, k=50)
                            prediction_cache[cache_key] = token_predictions
                            log(f"  type '{ch}' -> token_predictions (first 10): {[p.strip() for p in token_predictions[:10]]}")

                        # Filter token predictions for words starting with what we've typed
                        log(f"  type '{ch}' -> filtering token predictions for '{typed}' (canon: '{_canon(typed)}')")
                        new_filtered = [p.strip() for p in token_predictions
                                      if _canon(p).startswith(_canon(typed)) and p.strip() not in filtered]

                        if new_filtered:
                            log(f"  type '{ch}' -> found {len(new_filtered)} new matches: {new_filtered[:k]}")
                        else:
                            log(f"  type '{ch}' -> no new matches from token-based prediction")

                # Add new matches to filtered
                if new_filtered:
                    filtered.extend(new_filtered)

                # 4. Combine: prefer filtered, but supplement with suggest_current if needed
                if len(filtered) >= k:
                    partial = filtered[:k]
                else:
                    current_preds = P.suggest_current(ctx, k=k)
                    log(f"  type '{ch}' -> suggest_current: {current_preds}")
                    # Combine filtered + current, deduplicate, take top k
                    partial = filtered + [p for p in current_preds if p not in filtered]
                    partial = partial[:k]

                log(f"  type '{ch}' -> final partial:", partial)

                def _is_useful(pred_word: str) -> bool:
                    return (_canon(gold_raw).startswith(_canon(pred_word))
                            and len(pred_word) > len(typed) <= L)

                # Only consider predictions that FULLY complete the word (no remainder)
                match_idx = next((j for j, s in enumerate(partial)
                                   if _canon(s) == _canon(gold_raw)), None)
                if match_idx is not None and pos < L:
                    raw = partial[match_idx].strip()
                    accept_word = _strip_outer_punct(raw)
                    saved_part  = accept_word[len(typed):]
                    if not saved_part:
                        continue  # adds nothing new

                    # Check if this completes the entire word (no suffix to type)
                    suffix = gold_core[len(accept_word):]
                    if not suffix:
                        # Full completion - count for RWKS
                        keys_used += 1  # accept key
                        ctx       += saved_part
                        typed     += saved_part
                        found_rwks = True
                        t_first, r_first = pos, match_idx + 1
                        log(f"  ACCEPT '{accept_word}' (rank {r_first}) after {pos} letters – FULL COMPLETION")
                        break
                    else:
                        # Partial completion - still saves keystrokes but doesn't count for RWKS
                        keys_used += 1  # accept key
                        ctx       += saved_part
                        typed     += saved_part
                        log(f"  ACCEPT '{accept_word}' (rank {match_idx + 1}) after {pos} letters – auto-insert '{saved_part}' (partial, not counted for RWKS)")
                        keys_used += len(suffix)
                        ctx += suffix
                        log(f"  type remainder '{suffix}'")
                        # Don't set found_rwks = True, so RWKS stays 0 for this word
                        break
        if not found_rwks:
            t_first, r_first = L, None
        rwks = (1 - t_first / L) * (1 / r_first) if r_first and r_first <= 3 else 0.0
        rwks_sum += rwks; log(f"RWKS contrib: {rwks:.3f}")

        ctx += gold_punc
        if i < len(words) - 1:
            ctx += " "

    kss  = (baseline - keys_used) / baseline if baseline else 0.0
    mrr  = rr_sum / events if events else 0.0
    rwks = rwks_sum / events if events else 0.0
    log("Sentence summary:", dict(KSS=kss, MRR_3=mrr, RWKS_3=rwks))

    return dict(keys_normal=baseline, keys_used=keys_used,
                rr_sum=rr_sum, rwks_sum=rwks_sum, events=events)


def _bucket_name(n_words: int) -> str:
    if   n_words <= 5:   return "1-5"
    elif n_words <= 10:  return "5-10"
    elif n_words <= 15:  return "10-15"
    elif n_words <= 20:  return "15-20"
    elif n_words <= 30:  return "20-30"
    else:                return "30+"


def find_txt_files(test_suite_dir: str) -> list:
    txt_files = []

    txt_files.append("./test.txt")

    return txt_files

def evaluate_file(file_path: str, predictor: Predictor, args, log: Logger, sentence_starters: list = None) -> dict:
    """Evaluate a single txt file and return results."""
    raw_sentences = [l.strip() for l in Path(file_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not raw_sentences:
        return {"error": "Empty file"}

    # Initialize text cleaner
    cleaner = AfrikaansTextCleaner()

    # Clean sentences using the same pipeline used during training
    sentences = []
    for i, sentence in enumerate(raw_sentences):
        cleaned = cleaner.clean_line(sentence)
        if cleaned and len(cleaned.split()) > 0:  # Only keep non-empty sentences with actual words
            sentences.append(cleaned)
        elif args.verbose:
            print(f"DEBUG: Sentence {i+1} cleaned to empty: '{sentence[:50]}...' -> '{cleaned}'")

    if not sentences:
        print(f"WARNING: All {len(raw_sentences)} sentences in {file_path} were cleaned to empty")
        # Fallback: use minimal cleaning (just basic normalization)
        sentences = []
        for sentence in raw_sentences:
            # Minimal cleaning: just normalize whitespace and basic character fixes
            minimal_clean = re.sub(r'\s+', ' ', sentence.strip().lower())
            if minimal_clean and len(minimal_clean.split()) > 0:
                sentences.append(minimal_clean)

        if not sentences:
            return {"error": "No valid sentences after cleaning"}

    # overall running totals
    totals = dict(keys_normal=0, keys_used=0, rr_sum=0.0, rwks_sum=0.0, events=0)

    # per-bucket running totals
    bucket_totals = defaultdict(lambda: dict(
        keys_normal=0, keys_used=0, rr_sum=0.0, rwks_sum=0.0, events=0, count=0
    ))

    for sent in sentences:
        res = eval_sentence(sent, predictor, args.top_k, log, sentence_starters)

        # overall
        for k in totals:
            totals[k] += res[k]

        # bucketed
        bname = _bucket_name(len(sent.split()))
        bucket_totals[bname]["count"] += 1
        for k in ("keys_normal", "keys_used", "rr_sum", "rwks_sum", "events"):
            bucket_totals[bname][k] += res[k]

    overall_kss  = ((totals["keys_normal"] - totals["keys_used"]) / totals["keys_normal"]
                    if totals["keys_normal"] else 0.0)
    overall_mrr  = totals["rr_sum"]   / totals["events"] if totals["events"] else 0.0
    overall_rwks = totals["rwks_sum"] / totals["events"] if totals["events"] else 0.0

    by_length = {}
    for bname, d in bucket_totals.items():
        if d["events"]:
            kss_b  = ((d["keys_normal"] - d["keys_used"]) / d["keys_normal"]) if d["keys_normal"] else 0.0
            mrr_b  = d["rr_sum"]   / d["events"]
            rwks_b = d["rwks_sum"] / d["events"]
        else:
            kss_b = mrr_b = rwks_b = 0.0
        by_length[bname] = dict(
            count=d["count"],
            KSS=kss_b,
            MRR_3=mrr_b,
            RWKS_3=rwks_b
        )

    return {
        "file_name": os.path.basename(file_path),
        "file_path": file_path,
        "total_sentences": len(sentences),
        "Overall": dict(KSS=overall_kss, MRR_3=overall_mrr, RWKS_3=overall_rwks),
        "ByLength": by_length
    }


def main():
    print("start")
    ap = argparse.ArgumentParser(description="Evaluate 12k vocab GPT model on all txt files in test suite")
    ap.add_argument("-t", "--tokenizer", default="../model/tokeniser.json",
                    help="Path to tokenizer JSON file")
    ap.add_argument("-c", "--checkpoint", default="../model/Afrikaans_NWP_GPT.pt",
                    help="Path to model checkpoint")
    ap.add_argument("--test-suite-dir", default=".", help="test suite directory")
    ap.add_argument("--verbose", action="store_true", help="print step-by-step trace")
    ap.add_argument("--top-k",  type=int, default=3)
    ap.add_argument("--delay",  type=float, default=0.0)
    args = ap.parse_args()

    print(f"Loading tokenizer from: {args.tokenizer}")
    tok = HFTokenizerWrapper(args.tokenizer)
    print(f"Tokenizer vocab size: {tok.vocab_size()}")

    print(f"Loading model from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    # Handle different checkpoint formats
    if 'model_state' in checkpoint:
        model_state = checkpoint['model_state']
        config_dict = checkpoint.get('config', {})
    else:
        model_state = checkpoint
        config_dict = {}

    # Create config - use checkpoint config if available, otherwise defaults
    cfg = GPTConfig(
        block_size=config_dict.get('block_size', 32),
        vocab_size=tok.vocab_size(),
        n_layer=config_dict.get('n_layer', 6),
        n_head=config_dict.get('n_head', 8),
        n_embd=config_dict.get('n_embd', 256),
        dropout=0.0  # Always 0 for inference
    )

    print(f"Model config: layers={cfg.n_layer}, heads={cfg.n_head}, embd={cfg.n_embd}, block_size={cfg.block_size}")

    model = GPT(cfg)
    model.load_state_dict(model_state)
    predictor = Predictor(model, tok, block=cfg.block_size, delay=args.delay)

    log = Logger(args.verbose)

    # Load sentence starters for cold start handling
    sentence_starters = load_sentence_starters()
    print(f"Loaded {len(sentence_starters)} sentence starters for cold start handling")

    # Find all txt files
    txt_files = find_txt_files(args.test_suite_dir)
    if not txt_files:
        print("No txt files found in test suite directories", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(txt_files)} txt files to evaluate:")
    for file_path in txt_files:
        print(f"  - {os.path.basename(file_path)}")

    # Evaluate each file
    all_results = []
    for file_path in txt_files:
        print(f"\n{'='*60}")
        print(f"Evaluating: {os.path.basename(file_path)}")
        print(f"{'='*60}")

        try:
            result = evaluate_file(file_path, predictor, args, log, sentence_starters)
            all_results.append(result)

            # Print individual file results
            print(f"\nResults for {result['file_name']}:")
            print(f"Total sentences: {result['total_sentences']}")
            print(f"Overall KSS: {result['Overall']['KSS']:.4f}")
            print(f"Overall MRR@3: {result['Overall']['MRR_3']:.4f}")
            print(f"Overall RWKS@3: {result['Overall']['RWKS_3']:.4f}")

            if result['ByLength']:
                print("\nBy sentence length:")
                for bucket, metrics in result['ByLength'].items():
                    print(f"  {bucket} words ({metrics['count']} sentences): "
                          f"KSS={metrics['KSS']:.4f}, MRR@3={metrics['MRR_3']:.4f}, RWKS@3={metrics['RWKS_3']:.4f}")

        except Exception as e:
            print(f"Error evaluating {file_path}: {e}")
            all_results.append({
                "file_name": os.path.basename(file_path),
                "file_path": file_path,
                "error": str(e)
            })

    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")

    successful_results = [r for r in all_results if "error" not in r]
    failed_results = [r for r in all_results if "error" in r]

    if successful_results:
        print(f"\nSuccessfully evaluated {len(successful_results)} files:")
        for result in successful_results:
            print(f"  {result['file_name']}: "
                  f"KSS={result['Overall']['KSS']:.4f}, "
                  f"MRR@3={result['Overall']['MRR_3']:.4f}, "
                  f"RWKS@3={result['Overall']['RWKS_3']:.4f}")

    if failed_results:
        print(f"\nFailed to evaluate {len(failed_results)} files:")
        for result in failed_results:
            print(f"  {result['file_name']}: {result['error']}")

    # Calculate overall averages
    if successful_results:
        avg_kss = sum(r['Overall']['KSS'] for r in successful_results) / len(successful_results)
        avg_mrr = sum(r['Overall']['MRR_3'] for r in successful_results) / len(successful_results)
        avg_rwks = sum(r['Overall']['RWKS_3'] for r in successful_results) / len(successful_results)

        print(f"\nOverall averages across all files:")
        print(f"  Average KSS: {avg_kss:.4f}")
        print(f"  Average MRR@3: {avg_mrr:.4f}")
        print(f"  Average RWKS@3: {avg_rwks:.4f}")

    # Save detailed results to JSON
    output_file = "test_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to: {output_file}")

    print("Done!")

if __name__ == "__main__":
    main()
