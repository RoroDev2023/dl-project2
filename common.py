"""Shared pieces: data loading, answer parser, rewards, scoring, LoRA presets.

Everything that must be IDENTICAL between training, validation and the Kaggle
submission lives here, so there is one source of truth.

If the course's official parser differs from `parse_final`, replace the body of
`parse_final` with the official one and nothing else needs to change.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128          # competition rule: at most 128 new tokens
PARAM_CAP = 1_000_000          # competition rule: <= 1M trainable params
DATA_DIR = Path(__file__).resolve().parent / "data"

# ---------------------------------------------------------------- data

def load_split(split_or_path: str) -> list[dict]:
    """'train' | 'validation' | 'test' or a path to a CSV with the same columns."""
    p = Path(split_or_path)
    if not p.suffix:
        p = DATA_DIR / f"{split_or_path}.csv"
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r.get("answer") not in (None, ""):
            r["answer"] = int(r["answer"])
        else:
            r["answer"] = None
        r["template"] = template_of(r["expression"])
    return rows


def template_of(expr: str) -> str:
    """'43 * 73 - 39' -> 'N * N - N'. Used ONLY for analysis/logging, never in the prompt."""
    return re.sub(r"\d+", "N", expr.strip())

# ---------------------------------------------------------------- parser

_FINAL_RE = re.compile(r"FINAL:\s*(-?\d+)")


def parse_final(text: str) -> int | None:
    """Return the integer after the LAST 'FINAL:' in the completion, else None.

    Deliberately strict: digits only (no commas / decimals), so '1,234' parses
    as 1 and counts as wrong - same as a typical official parser would.
    """
    m = _FINAL_RE.findall(text or "")
    if not m:
        return None
    try:
        return int(m[-1])
    except ValueError:
        return None


def has_trailing_text(text: str) -> bool:
    """True if anything other than whitespace follows the FINAL line."""
    idx = (text or "").rfind("FINAL:")
    if idx < 0:
        return False
    rest = text[idx:].split("\n", 1)
    return len(rest) > 1 and rest[1].strip() != ""

# ---------------------------------------------------------------- comparison annotation
# "6992 - 36 (92 >= 36) = 6956": the model writes the last-two-digit comparison before the result.
CMP_RE = re.compile(r"\s*\((\d+) (>=|<) (\d+)\)")


def strip_cmp(text: str) -> str:
    """Remove '(92 >= 36)' annotations so the arithmetic can be checked / parsed as before."""
    return CMP_RE.sub("", text)


def cmp_ok(line: str):
    """None if no annotation; else True/False: is '(l2 op c)' consistent with 'X - c' on this line?"""
    m = CMP_RE.search(line)
    if not m:
        return None
    l2, op, c = int(m.group(1)), m.group(2), int(m.group(3))
    lhs = strip_cmp(line).split("=")[0]
    mm = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", lhs)
    if not mm:
        return False
    X, cc = int(mm.group(1)), int(mm.group(2))
    return l2 == X % 100 and c == cc and ((l2 >= c) == (op == ">="))

# ---------------------------------------------------------------- reversed-digit annotation
# "6992 - 36 = ~6596 = 6956": digits from the ones place up (carry/borrow order), then the result.
REV_RE = re.compile(r"\s*=\s*~(\d+)")


def strip_rev(text: str) -> str:
    return REV_RE.sub("", text)


def rev_ok(line: str):
    """None if no '~digits'; else True/False: do the reversed digits flip into the next result?"""
    ms = list(re.finditer(r"~(\d+)\s*=\s*(-?\d+)", line))
    if not ms:
        return None if "~" not in line else False
    return all(m.group(1)[::-1] == m.group(2) for m in ms)


def clean_line(line: str) -> str:
    """Remove all annotations (comparisons, reversed digits) -> plain 'a op b = c' arithmetic."""
    return strip_cmp(strip_rev(line))

# ---------------------------------------------------------------- rewards
# Each reward fn follows TRL's signature: f(prompts, completions, **kwargs) -> list[float]
# TRL sums all reward functions (optionally weighted) and logs each one separately.
# Dataset columns (e.g. `answer`) arrive as kwargs lists aligned with completions.


def _texts(completions) -> list[str]:
    out = []
    for c in completions:
        if isinstance(c, list):           # conversational: [{"role": "assistant", "content": ...}]
            out.append(c[0]["content"] if c else "")
        else:
            out.append(c)
    return out


def reward_correct(prompts, completions, answer, **kwargs) -> list[float]:
    """1.0 if FINAL answer matches the training label, else 0."""
    return [1.0 if parse_final(t) == int(a) else 0.0 for t, a in zip(_texts(completions), answer)]


def reward_format(prompts, completions, answer, **kwargs) -> list[float]:
    """0.1 for a parseable but wrong answer (starter scheme: 1.0 / 0.1 / 0.0 overall)."""
    out = []
    for t, a in zip(_texts(completions), answer):
        p = parse_final(t)
        out.append(0.1 if (p is not None and p != int(a)) else 0.0)
    return out


def make_length_penalty(max_len: int = MAX_NEW_TOKENS, soft_len: int = 96,
                        overflow_coef: float = 0.2, trunc_pen: float = 0.2,
                        trailing_pen: float = 0.05):
    """Penalty for long / truncated / messy completions.

    - linear penalty for tokens beyond `soft_len` (up to -overflow_coef at max_len)
    - extra -trunc_pen if the completion hit max_len (likely cut before FINAL)
    - -trailing_pen if text continues after the FINAL line
    """
    def reward_length(prompts, completions, **kwargs) -> list[float]:
        texts = _texts(completions)
        ids = kwargs.get("completion_ids")
        out = []
        for i, t in enumerate(texts):
            n = len(ids[i]) if ids is not None else max(1, len(t) // 2)  # rough fallback
            pen = 0.0
            if n > soft_len:
                pen -= overflow_coef * min(1.0, (n - soft_len) / max(1, max_len - soft_len))
            if n >= max_len and parse_final(t) is None:
                pen -= trunc_pen
            if has_trailing_text(t):
                pen -= trailing_pen
            out.append(pen)
        return out
    return reward_length


def build_reward_funcs(name: str, soft_len: int = 96) -> list:
    """Reward variants for ablations.

    starter : 1.0 correct / 0.1 formatted-but-wrong / 0.0 otherwise (course baseline)
    binary  : 1.0 correct / 0.0 otherwise
    shaped  : starter + length/truncation/trailing-text penalty
    """
    if name == "starter":
        return [reward_correct, reward_format]
    if name == "binary":
        return [reward_correct]
    if name == "shaped":
        return [reward_correct, reward_format, make_length_penalty(soft_len=soft_len)]
    raise ValueError(f"unknown reward '{name}'")

# ---------------------------------------------------------------- scoring

def summarize(rows: list[dict]) -> dict:
    """rows need: difficulty, template, correct(bool), parsed(None|int), n_tokens, truncated."""
    def acc(rs):
        return round(sum(r["correct"] for r in rs) / max(1, len(rs)), 5)
    by_d, by_t = defaultdict(list), defaultdict(list)
    for r in rows:
        by_d[r["difficulty"]].append(r)
        by_t[r["template"]].append(r)
    return {
        "n": len(rows),
        "overall": acc(rows),
        "by_difficulty": {d: acc(by_d[d]) for d in ("easy", "medium", "hard") if d in by_d},
        "by_template": {t: acc(v) for t, v in sorted(by_t.items())},
        "n_wrong": sum(not r["correct"] for r in rows),
        "n_format_fail": sum(r["parsed"] is None for r in rows),
        "n_truncated": sum(bool(r["truncated"]) for r in rows),
        "mean_tokens": round(sum(r["n_tokens"] for r in rows) / max(1, len(rows)), 1),
        "max_tokens": max((r["n_tokens"] for r in rows), default=0),
    }


def print_summary(s: dict, title: str = "") -> None:
    if title:
        print(f"\n=== {title} ===")
    print(f"overall accuracy : {s['overall']:.4f}  ({s['n'] - s['n_wrong']}/{s['n']})")
    for d, a in s["by_difficulty"].items():
        print(f"  {d:<7}        : {a:.4f}")
    for t, a in s["by_template"].items():
        print(f"    {t:<13}  : {a:.4f}")
    print(f"format failures  : {s['n_format_fail']}   truncated: {s['n_truncated']}   "
          f"tokens mean/max: {s['mean_tokens']}/{s['max_tokens']}")


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# ---------------------------------------------------------------- LoRA presets
# Qwen2.5-0.5B: hidden 896, MLP 4864, 24 layers, 14 q-heads / 2 kv-heads of dim 64 (k,v out = 128)
# params per adapted matrix = r * (d_in + d_out)
#   q,o: r*1792   k,v: r*1024   gate,up,down: r*5760      (x 24 layers)

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

LORA_PRESETS = {
    #  name              default r, targets,                  per-module rank overrides,    expected params
    "qv_r8":          dict(r=8, targets=["q_proj", "v_proj"], ranks={},                         expect=540_672),  # starter baseline
    "attn_r7":        dict(r=7, targets=ATTN,                 ranks={},                         expect=946_176),
    "mlp_r2":         dict(r=2, targets=MLP,                  ranks={},                         expect=829_440),
    "mlp_r2_qv_r1":   dict(r=2, targets=MLP + ["q_proj", "v_proj"], ranks={"q_proj": 1, "v_proj": 1}, expect=897_024),
    "mlp_r2_qv_r2":   dict(r=2, targets=MLP + ["q_proj", "v_proj"], ranks={},                  expect=964_608),
    "attn_r3_mlp_r1": dict(r=1, targets=ATTN + MLP,           ranks={m: 3 for m in ATTN},       expect=820_224),
    "all_r1":         dict(r=1, targets=ATTN + MLP,           ranks={},                         expect=549_888),
}


def build_lora_config(preset: str, alpha_mult: float = 2.0, dropout: float = 0.0):
    """alpha = alpha_mult * rank for every module, so the LoRA scale alpha/r is the same everywhere."""
    from peft import LoraConfig
    p = LORA_PRESETS[preset]
    return LoraConfig(
        r=p["r"],
        lora_alpha=alpha_mult * p["r"],
        target_modules=p["targets"],
        rank_pattern=dict(p["ranks"]),
        alpha_pattern={m: alpha_mult * rk for m, rk in p["ranks"].items()},
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_adapter_params(adapter_dir: str) -> int:
    """Count LoRA params straight from a saved adapter (adapter_model.safetensors)."""
    from safetensors import safe_open
    path = Path(adapter_dir) / "adapter_model.safetensors"
    n = 0
    with safe_open(str(path), framework="pt") as f:
        for k in f.keys():
            if "lora_" in k:
                n += _prod(f.get_slice(k).get_shape())
    return n


def _prod(shape) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out
