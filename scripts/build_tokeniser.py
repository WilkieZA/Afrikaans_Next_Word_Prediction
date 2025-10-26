#!/usr/bin/env python3
"""
ByteLevel BPE Tokeniser Builder for Afrikaans NWP
==================================================

Author: Louis Wilkinson (25948873)
BDatSci Research Project 2025

This script builds a ByteLevel BPE tokeniser aligned to the cleaned Afrikaans corpus.

Features:
- Corpus is lowercased (except 'R' in 'R<NUM>')
- Special tokens: <NAME>, <URL>, <EMAIL>, <PHONE>, <NUM>, <EMOJI>
- Afrikaans contractions are atomic (ek's, jy's, 'n, etc.)
- Common abbreviations (dr., mnr., m.a.w., jan., etc.)
- NFC normalisation with ByteLevel pre-tokeniser
- Byte fallback for full coverage

Usage:
    python build_tokeniser.py --train-file train.txt --vocab-size 12000
"""

import os
import re
import json
from collections import Counter

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.normalizers import Sequence, NFC
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPre
from tokenizers.processors     import ByteLevel as ByteLevelProc
from tokenizers.decoders       import ByteLevel as ByteLevelDec


# -----------------------------
# Config — adjust if needed
# -----------------------------

DATA_PATH = "../data/train.txt"
DATA_PATH_2 = "../data/validation.txt"

# Vocabulary size: 12k tokens
TARGET_VOCAB_SIZE = 12000

OUT_DIR = "../model"
TOKENISER_JSON = os.path.join(OUT_DIR, "tokeniser.json")

AFR_CONTRACTIONS = [
    # is-contractions
    "ek's", "jy's", "hy's", "sy's", "ons's", "julle's", "hulle's", "hier's", "daar's",
    # het-contractions (subset)
    "jy't", "hy't", "sy't",
    # short pronouns/articles
    "'k", "'t", "'n",
    # possessives
    "s'n", "'s",
]

AFR_ABBREVS_LOWER = [
    "dr.", "mnr.", "mev.", "mej.", "prof.", "ds.", "bv.", "nl.", "ens.",
    "a.g.v.", "d.w.s.", "n.a.v.", "d.m.v.", "i.p.v.", "m.a.w.", "m.b.t.", "o.a.",
    # month abbreviations (lowercase in cleaned text)
    "jan.", "feb.", "mrt.", "apr.", "mei.", "jun.", "jul.", "aug.", "sep.", "okt.", "nov.", "des.",
]

PLACEHOLDERS = ["<unk>", "<pad>", "<NAME>", "<URL>", "<EMAIL>", "<PHONE>", "<NUM>", "<EMOJI>"]

SPECIAL_TOKENS = PLACEHOLDERS + AFR_CONTRACTIONS + AFR_ABBREVS_LOWER

# -----------------------------
# Helpers
# -----------------------------

def read_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def count_placeholder_rate(text: str, tag: str):
    n = text.count(tag)
    total = len(text)
    per100k = (n * 1e5 / total) if total else 0.0
    print(f"{tag}: {n} occurrences; {per100k:.1f} per 100k chars")

def build_tokenizer(vocab_size: int):
    """
    Construct a ByteLevel BPE tokenizer with:
    - NFC normaliser,
    - ByteLevel pre-tokenizer (add_prefix_space=True),
    - ByteLevel post-processor/decoder,
    - byte_fallback=True,
    - special tokens (incl. placeholders and apostrophe contractions).
    """
    tok = Tokenizer(BPE(unk_token="<unk>", byte_fallback=True))
    tok.normalizer = Sequence([NFC()])
    tok.pre_tokenizer = ByteLevelPre(add_prefix_space=True, use_regex=True)
    tok.post_processor = ByteLevelProc(trim_offsets=True)
    tok.decoder = ByteLevelDec()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevelPre.alphabet(),
        show_progress=True,
    )
    return tok, trainer

def quick_validation(tokenizer: Tokenizer):
    """
    Sanity checks tailored to the cleaned corpus:
    - No accidental masking inside compounds (Koos vs appelkoos) -> cleaner lowercases; names masked upstream.
    - Apostrophe units are atomic.
    - Ġ behaviour after trailing space.
    - R<NUM> is treated as 'R' + '<NUM>' (adjacent).
    """
    samples = [
        "koos loop huis toe.",
        "ek eet 'n appelkoos.",
        "ek is ",
        "ek's bly",
        "hy't gesê",
        "sy foon is s'n.",
        "dit is <name>.",
        "hier is <url> en <email>.",
        "stuur 'n sms na <phone>.", 
        "dit kos R<NUM>.",
        "ek het <emoji> gelag.",
    ]
    for s in samples:
        # normalise placeholder case in case the sample uses lower variants
        s = re.sub(r"<name>", "<NAME>", s)
        s = re.sub(r"<url>", "<URL>", s)
        s = re.sub(r"<email>", "<EMAIL>", s)
        s = re.sub(r"<phone>", "<PHONE>", s)
        s = re.sub(r"<num>", "<NUM>", s)
        s = re.sub(r"<emoji>", "<EMOJI>", s)

        enc = tokenizer.encode(s)
        print(f"{s} -> {enc.tokens}")

def save_tokenizer(tokenizer: Tokenizer, out_json: str):
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    tokenizer.save(out_json)
    print(f"Tokenizer saved to {out_json}")

# -----------------------------
# Main
# -----------------------------

def main():
    # Read cleaned data
    text = read_text(DATA_PATH) + read_text(DATA_PATH_2)

    # Log placeholder rates (helps tune masking/normalisation aggressiveness)
    for tag in ["<NAME>", "<URL>", "<EMAIL>", "<PHONE>", "<NUM>", "<EMOJI>"]:
        count_placeholder_rate(text, tag)

    # Build tokenizer + trainer
    tokenizer, trainer = build_tokenizer(TARGET_VOCAB_SIZE)

    # Train
    print(f"Training BPE tokenizer on {DATA_PATH} with vocab_size={TARGET_VOCAB_SIZE} ...")
    tokenizer.train(files=[DATA_PATH], trainer=trainer)

    # Save
    save_tokenizer(tokenizer, TOKENISER_JSON)

    # Validate behaviour on key strings
    print("\nSanity-check tokenization:")
    quick_validation(tokenizer)

    # Dump a tiny summary (IDs for specials)
    with open(TOKENISER_JSON, "r", encoding="utf-8") as f:
        tok_cfg = json.load(f)
    vocab = tok_cfg.get("model", {}).get("vocab", {})
    print("\nSpecial token IDs:")
    for t in SPECIAL_TOKENS:
        print(f"  {t}: {vocab.get(t, 'N/A')}")

if __name__ == "__main__":
    main()
