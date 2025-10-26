#!/usr/bin/env python3
"""
Afrikaans Next-Word Prediction Demo Application
================================================

Author: Louis Wilkinson (25948873)
BDatSci Research Project 2025

Interactive demonstration of the Afrikaans next-word prediction model.

Features:
- Real-time word predictions as the user types
- Token-aware prediction strategy (m-1 token approach)
- GUI interface using tkinter
- Comprehensive text cleaning pipeline
- 12k vocabulary ByteLevel BPE tokeniser

Usage:
    python demo.py

Or use the provided shell script:
    bash run_demo.sh
"""

import os, sys, threading, re, unicodedata, torch, tkinter as tk
from tkinter import ttk, font
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

device = torch.device("cpu")

from train_model import GPT, GPTConfig, HFTokenizerWrapper
from text_cleaner import AfrikaansTextCleaner

TOKENISER_PATH = "../model/tokeniser.json"
CHECKPOINT_PATH = "../model/Afrikaans_NWP_GPT.pt"

text_cleaner = AfrikaansTextCleaner()

tokenizer = HFTokenizerWrapper(TOKENISER_PATH)
BLOCK = 32
config = GPTConfig(block_size=BLOCK, vocab_size=tokenizer.vocab_size(), n_layer=6, n_head=8, n_embd=256, dropout=0.0)
model = GPT(config)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
    model.load_state_dict(checkpoint['model_state'])
else:
    model.load_state_dict(checkpoint)

model.eval()
model.to(device)

for block in model.transformer.h:
    original_forward = block.forward
    def make_forward(blk):
        def forward_no_checkpoint(x):
            x = x + blk.attn(blk.ln_1(x))
            x = x + blk.mlp(blk.ln_2(x))
            return x
        return forward_no_checkpoint
    block.forward = make_forward(block)

_SP_TOKENS = ("Ġ", "▁")
RE_CONTROL = re.compile(r"[\u0000-\u001F\u007F-\u009F]")
RE_MULTI_PUNCT = re.compile(r"[!?.]{2,}$")
RE_BAD_BYTES = re.compile(r"[ÂÃĂĆĈĊČĐ]")
_WORD_CHAR = re.compile(r"[\w\-']", re.UNICODE)

def _repair(s: str) -> str:
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s.encode("latin-1", "ignore").decode("utf-8", "ignore")

def _clean(piece: str, *, lead=False) -> str:
    for t in _SP_TOKENS:
        piece = piece.replace(t, " ")
    piece = piece.lstrip(); piece = (" "+piece) if lead else piece
    piece = _repair(piece).replace("�", ""); piece = RE_CONTROL.sub("", piece)
    piece = unicodedata.normalize("NFC", piece)
    piece = piece.encode("utf-8", "ignore").decode("utf-8", "ignore")
    piece = re.sub(r'[.,!?;:]+$', '', piece)
    return "" if RE_BAD_BYTES.search(piece) else piece

def clean_input_text(text: str) -> str:
    if not text.strip():
        return text

    cleaned = text_cleaner.clean_line(text)

    if not cleaned:
        return text.lower()

    return cleaned

encode = lambda txt: tokenizer.encode(clean_input_text(txt)).ids[-BLOCK:]

@torch.no_grad()
def _forward(ids):
    ids = ids[-BLOCK:]
    if not ids: return None
    return torch.softmax(model(torch.tensor([ids], dtype=torch.long, device=device))[0,-1,:], dim=-1)

_in_word = lambda txt: bool(txt.rstrip("\n") and _WORD_CHAR.match(txt.rstrip("\n")[-1]))

SWEAR_WORDS = {
    "fok", "fokken", "fokkol", "foken", "poes", "nai", "naier",
    "kont", "kaffer", "myt", "meit", "kak", "fuck",
    "cunt", "shit", "pussy", "piel", "koelie", "meid",
    "meide", "poesie", "jisis", "yasis", "jissis", "nigger"
}

def _is_swear_word(word: str) -> bool:
    """Check if a word is in the swear word list (case-insensitive)."""
    return word.lower().strip() in SWEAR_WORDS

import string
_PUNCT_PATTERN = re.compile(rf"^[\s{re.escape(string.punctuation)}]+|[\s{re.escape(string.punctuation)}]+$")

def _canon(s: str) -> str:
    # Check cache first
    if s in _canon_cache:
        return _canon_cache[s]

    s_stripped = s.strip()
    s_no_punct = _PUNCT_PATTERN.sub("", s_stripped)
    result = "".join(
        ch for ch in unicodedata.normalize("NFD", s_no_punct.lower())
        if unicodedata.category(ch) != "Mn"
    )
    _canon_cache[s] = result
    return result

def load_sentence_starters(path="sentence_starters_top100.txt"):
    """Load sentence starters for cold start predictions (filtered for swear words)."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            starters = [line.strip() for line in f if line.strip() and not _is_swear_word(line.strip())]
        return starters
    except FileNotFoundError:
        print(f"Warning: {path} not found, cold start fallback disabled")
        return []

_sentence_starters = load_sentence_starters()

_prediction_cache = {}
_clean_predictions_cache = []
_canon_cache = {}
_accumulated_predictions = []

@torch.no_grad()
def suggest_current(txt, k: int = 3):
    """
    Suggest completions for the current word using TOKENISATION-AWARE PREDICTION:
    1. Filter from accumulated predictions (all predictions seen during word)
    2. If not enough, get new predictions from clean context
    3. m-1 token approach: use first m-1 tokens for context, filter against partial word
    4. Fallback to m tokens if m-1 yields insufficient matches
    5. Final fallback to original suggest_current logic

    KEY: Predictions are accumulated throughout typing, prioritizing earlier encounters
    """
    global _prediction_cache, _clean_predictions_cache, _accumulated_predictions

    ids = encode(txt.rstrip("\n"))
    if not ids:
        return []

    partial = txt.rstrip().split()[-1] if txt.strip() else ""
    if not partial:
        return []

    words = txt.rstrip().split()
    if len(words) <= 1:
        ctx_before = ""
    else:
        ctx_before = " ".join(words[:-1])

    partial_canon = _canon(partial)

    # STEP 1: Filter from accumulated predictions (prioritize earlier predictions)
    filtered = []
    seen = set()
    for p in _accumulated_predictions:
        if len(filtered) >= k:
            break
        p_stripped = p.strip()
        if p_stripped not in seen and _canon(p_stripped).startswith(partial_canon) and not _is_swear_word(p_stripped):
            filtered.append(p_stripped)
            seen.add(p_stripped)

    # STEP 2: If we don't have enough, get fresh predictions from clean context
    if len(filtered) < k:
        # Initialize clean predictions cache if needed
        if not _clean_predictions_cache:
            if ctx_before:
                _clean_predictions_cache = suggest_next(ctx_before, k=50)
            else:
                _clean_predictions_cache = _sentence_starters[:50] if _sentence_starters else []

        # Add to accumulated predictions and filter
        for p in _clean_predictions_cache:
            p_stripped = p.strip()
            if p_stripped not in seen and not _is_swear_word(p_stripped):
                _accumulated_predictions.append(p_stripped)
                seen.add(p_stripped)
                if _canon(p_stripped).startswith(partial_canon):
                    filtered.append(p_stripped)
                    if len(filtered) >= k:
                        break

    # STEP 3: Tokenisation-aware m-1 approach
    if len(filtered) < k:
        typed_tokens = tokenizer.encode(partial).ids
        num_tokens = len(typed_tokens)

        if num_tokens == 1:
            # When m=1, clean context predictions already filtered above (STEP 2)
            # No need for token-based fallback
            pass
        else:
            # m > 1: Use first m-1 tokens for context
            prefix_tokens = typed_tokens[:num_tokens - 1]
            token_prefix = tokenizer.decode(prefix_tokens)
            token_prefix_clean = _clean(token_prefix).replace(" ", "")

            # Build context with m-1 tokens
            if ctx_before:
                token_ctx = ctx_before + " " + token_prefix_clean
            else:
                token_ctx = token_prefix_clean

            # Check cache for m-1 predictions
            cache_key = (token_ctx, num_tokens - 1)
            if cache_key in _prediction_cache:
                token_predictions = _prediction_cache[cache_key]
            else:
                token_predictions = _get_completions(token_ctx, k=50)
                _prediction_cache[cache_key] = token_predictions

            for p in token_predictions:
                if len(filtered) >= k:
                    break
                p_stripped = p.strip()
                if p_stripped not in seen and not _is_swear_word(p_stripped):
                    _accumulated_predictions.append(p_stripped)
                    seen.add(p_stripped)
                    if _canon(p_stripped).startswith(partial_canon):
                        filtered.append(p_stripped)

            if len(filtered) < k:
                token_prefix_full = tokenizer.decode(typed_tokens)
                token_prefix_full_clean = _clean(token_prefix_full).replace(" ", "")

                if ctx_before:
                    token_ctx_full = ctx_before + " " + token_prefix_full_clean
                else:
                    token_ctx_full = token_prefix_full_clean

                cache_key_full = (token_ctx_full, num_tokens)
                if cache_key_full in _prediction_cache:
                    token_predictions_full = _prediction_cache[cache_key_full]
                else:
                    token_predictions_full = _get_completions(token_ctx_full, k=50)
                    _prediction_cache[cache_key_full] = token_predictions_full

                for p in token_predictions_full:
                    if len(filtered) >= k:
                        break
                    p_stripped = p.strip()
                    if p_stripped not in seen and not _is_swear_word(p_stripped):
                        _accumulated_predictions.append(p_stripped)
                        seen.add(p_stripped)
                        if _canon(p_stripped).startswith(partial_canon):
                            filtered.append(p_stripped)

    if len(filtered) < k:
        p = _forward(ids)
        if p is not None:
            for idx in p.topk(50).indices:
                if len(filtered) >= k:
                    break
                first = tokenizer.decode([idx.item()])
                if first.startswith((" ", "\n", *_SP_TOKENS)):
                    continue
                toks, cur = [idx.item()], ids + [idx.item()]
                for _ in range(4):
                    nxt = _forward(cur)
                    if nxt is None:
                        break
                    nxt_idx = nxt.topk(1).indices.item()
                    nxt_token = tokenizer.decode([nxt_idx])
                    if nxt_token.startswith((" ", "\n", *_SP_TOKENS)) or nxt_token.strip() in ".,!?;:-":
                        break
                    toks.append(nxt_idx)
                    cur.append(nxt_idx)
                piece = _clean(tokenizer.decode(toks)).replace(" ", "")
                if not piece or piece.lower() == partial.lower() or RE_MULTI_PUNCT.search(piece):
                    continue
                cand = partial + piece
                cand = re.sub(r'[.,!?;:]+$', '', cand)
                if cand not in seen and not _is_swear_word(cand):
                    _accumulated_predictions.append(cand)
                    seen.add(cand)
                    filtered.append(cand)

    return filtered[:k]

def _get_completions(ctx, k=50):
    ids = encode(ctx)
    p = _forward(ids)
    if p is None:
        return []
    out = []
    for idx in p.topk(50).indices:
        if len(out) >= k:
            break
        first = tokenizer.decode([idx.item()])
        if first.startswith((" ", "\n", *_SP_TOKENS)):
            continue
        toks, cur = [idx.item()], ids + [idx.item()]
        for _ in range(4):
            nxt = _forward(cur)
            if nxt is None:
                break
            nxt_idx = nxt.topk(1).indices.item()
            nxt_token = tokenizer.decode([nxt_idx])
            if nxt_token.startswith((" ", "\n", *_SP_TOKENS)) or nxt_token.strip() in ".,!?;:-":
                break
            toks.append(nxt_idx)
            cur.append(nxt_idx)
        piece = _clean(tokenizer.decode(toks)).replace(" ", "")
        if piece and piece not in out and not _is_swear_word(piece):
            out.append(piece)
    return out

@torch.no_grad()
def suggest_next(txt, k=3):
    global _prediction_cache, _clean_predictions_cache, _canon_cache, _accumulated_predictions

    _prediction_cache = {}
    _clean_predictions_cache = []
    _canon_cache = {}
    _accumulated_predictions = []

    # Cold start
    if not txt.strip():
        return _sentence_starters[:k] if _sentence_starters else []

    ids = encode(txt.rstrip())
    p = _forward(ids)

    # Cold start
    if p is None or not ids:
        return _sentence_starters[:k] if _sentence_starters else []

    out = []
    for idx in p.topk(60).indices:
        first = tokenizer.decode([idx.item()])
        if not first.startswith((" ", "\n", *_SP_TOKENS)):
            continue
        toks, cur = [idx.item()], ids + [idx.item()]
        for _ in range(4):
            nxt = _forward(cur)
            if nxt is None:
                break
            nxt_idx = nxt.topk(1).indices.item()
            nxt_token = tokenizer.decode([nxt_idx])
            if nxt_token.startswith((" ", "\n", *_SP_TOKENS)) or nxt_token.strip() in ".,!?;:-":
                break
            toks.append(nxt_idx)
            cur.append(nxt_idx)
        word = _clean(tokenizer.decode(toks), lead=True)
        if not word.strip() or RE_MULTI_PUNCT.search(word):
            continue
        word = re.sub(r'[.,!?;:]+$', '', word).strip()
        if word and word not in out and not _is_swear_word(word):
            out.append(word)
        if len(out) == k:
            break
    return out

class WordPredictorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("LA Wilkinson Afrikaans 12k Word-Predictor Demo (Tokenisation-Aware)")
        self.configure(bg="white")
        self.geometry("1000x580")

        self.body_size   = 22
        base             = font.nametofont("TkDefaultFont")
        self.body_family = base.actual("family")

        self._sticky_word  = None
        self._sticky_preds = []

        # build UI & timers
        self._build_ui()
        self._after = None

        self.after(50, self._predict_async)

    def _build_ui(self):
        header = ttk.Frame(self, padding=(10, 5))
        header.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(header, text="LA Wilkinson Afrikaans Next-word Prediction Demo", font=(self.body_family, 16, "bold")) \
            .pack(side=tk.LEFT, padx=4)

        ttk.Button(header, text="Quit", command=self.destroy) \
            .pack(side=tk.RIGHT, padx=4)

        ttk.Button(header, text="A−", command=self._smaller) \
            .pack(side=tk.RIGHT, padx=4)
        ttk.Button(header, text="A+", command=self._bigger) \
            .pack(side=tk.RIGHT)

        podium = ttk.Frame(self, padding=(20, 10))
        podium.pack(
            side=tk.BOTTOM,
            fill=tk.X,
            padx=20,
            pady=(0, 20),
        )
        self.pods = []
        style = ttk.Style()
        style.configure("Pod.TButton", relief="flat", background="white")
        style.configure("PodBold.TButton", relief="flat", background="white",
                        font=(self.body_family, self.body_size, "bold"))
        for i in range(3):
            btn_style = "PodBold.TButton" if i == 0 else "Pod.TButton"
            btn = ttk.Button(podium, text="", style=btn_style,
                             command=lambda idx=i: self._insert_pod(idx))
            btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=6)
            self.pods.append(btn)

        self.text = tk.Text(self, wrap="word", bd=0, highlightthickness=0,
                            bg="white", fg="black")
        self.text.pack(
            side=tk.TOP,
            fill=tk.BOTH,
            expand=True,
            padx=20,
            pady=(20, 0),
        )
        self.text.tag_configure("ghost", foreground="#888888")
        self.text.bind("<KeyPress>", self._on_key_press)
        self.text.bind("<KeyRelease>", self._key)
        self.text.bind("<Tab>", self._tab)

        self._update_fonts()

    def _on_key_press(self, event):
        self._delete_ghost()
        if self._after:
            self.after_cancel(self._after)
            self._after = None


    def _update_fonts(self):
        style = ttk.Style()
        style.configure("Pod.TButton", font=(self.body_family, self.body_size))
        style.configure("PodBold.TButton", font=(self.body_family, self.body_size, "bold"))

        body_font = (self.body_family, self.body_size)
        self.text.configure(font=body_font)
        self.text.tag_configure("ghost", font=body_font)


    def _bigger(self):
        self.body_size = min(self.body_size+2, 40); self._update_fonts()
    def _smaller(self):
        self.body_size = max(self.body_size-2, 12); self._update_fonts()

    def _delete_ghost(self):
        rng = self.text.tag_ranges("ghost");
        if rng: self.text.delete(rng[0], rng[1])
    def _insert_ghost(self, comp):
        if comp: self.text.insert("insert", comp, ("ghost",))

    def _key(self, _):
        self._delete_ghost()
        if self._after: 
            self.after_cancel(self._after)
            self._after = None

        txt    = self.text.get("1.0", tk.END)
        at_end = self.text.index("insert") == self.text.index("end-1c")

        self._sticky_word  = None
        self._sticky_preds = []

        if not _in_word(txt):
            self._sticky_word  = None
            self._sticky_preds = []

        # only run predictions after the user stops typing for 60ms
        self._after = self.after(60, self._predict_async)


    def _tab(self, e):
        rng = self.text.tag_ranges("ghost")
        if rng:
            self.text.tag_remove("ghost", rng[0], rng[1])
            self.text.mark_set("insert", rng[1])
            self.text.insert("insert", " ")  # Add space after accepting with tab
            return "break"
        return None

    # podium click
    def _insert_pod(self, idx):
        suggestion = self.pods[idx].cget("text")
        if not suggestion.strip(): return
        self._delete_ghost()
        if suggestion.startswith(" "):
            # simply insert (next‑word) with space
            self.text.insert("insert", suggestion.lstrip() if self.text.get("insert-1c").isspace() else suggestion)
            self.text.insert("insert", " ")
        else:
            # replace current partial word and add space
            if _in_word(self.text.get("1.0", "insert")):
                # Find start of current word by going backwards
                pos = self.text.index("insert")
                line_start = self.text.index("insert linestart")
                line_text = self.text.get(line_start, pos)

                # Find where the last word starts
                words_before = line_text.split()
                if words_before:
                    last_word = words_before[-1]
                    # Search backwards from cursor to find start of this word
                    chars_back = len(last_word)
                    word_start = self.text.index(f"insert-{chars_back}c")
                    self.text.delete(word_start, "insert")
            self.text.insert("insert", suggestion + " ")
        self._predict_async()

    def _predict_async(self):
        txt = self.text.get("1.0", tk.END)
        threading.Thread(target=self._predict, args=(txt,), daemon=True).start()
    def _predict(self, txt):
        preds = suggest_current(txt) if _in_word(txt) else suggest_next(txt)
        if _in_word(txt) and not preds: preds = suggest_next(txt)
        self.after(0, lambda: self._render(txt, preds))

    @staticmethod
    def _fold(s: str) -> str:
        """
        Accent-insensitive, case-insensitive folding used for prefix checks.
        'héT'  -> 'het'
        'Çafe' -> 'cafe'
        """
        import unicodedata
        return "".join(
            ch for ch in unicodedata.normalize("NFD", s.lower())
            if unicodedata.category(ch) != "Mn"
        )


    def _render(self, txt_before_cursor, preds):
        self._delete_ghost()
        at_end = self.text.index("insert") == self.text.index("end-1c")

        self._sticky_word  = None
        self._sticky_preds = []

        if preds and at_end:
            if _in_word(txt_before_cursor):
                # completing the current, partially-typed word
                current = self.text.get("insert linestart", "insert").split()[-1]
                if preds[0].startswith(current):
                    self._insert_ghost(preds[0][len(current):])
                    self._sticky_word  = preds[0]
                    self._sticky_preds = preds
            else:
                # suggesting the very next word (user hasn't typed any letters yet)
                last       = txt_before_cursor[-1] if txt_before_cursor else ""
                suggestion = preds[0].lstrip() if last.isspace() else preds[0]
                self._insert_ghost(suggestion)
                self._sticky_word  = suggestion
                self._sticky_preds = preds

        self._populate_pods(preds)


    def _populate_pods(self, preds):
        for i, btn in enumerate(self.pods):
            btn.config(text=(preds[i].lstrip() if i < len(preds) else ""))


# -------------------- MAIN --------------------
if __name__ == "__main__":
    WordPredictorApp().mainloop()
