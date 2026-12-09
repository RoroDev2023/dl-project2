"""Fixed prompt templates. The prompt depends ONLY on the expression text
(never on row id or difficulty label), as the competition rules require.

Few-shot exemplars are written out by hand as fixed text and all come from
train.csv (ids noted below). Nothing here computes arithmetic at inference.

Variants (pick with --prompt):
  starter : plain instruction, approximates the course starter prompt
  rules   : system rules for a step-by-step format, zero-shot
  fewshot : rules + 6 exemplars (one per question type), every step split up
  lite    : rules + 6 exemplars, only multiplications split up (shorter traces)
  split   : 6 exemplars, everything one line EXCEPT 2-digit x 2-digit, which is split
            into tens/ones products the model already does well (2-digit x 1-digit)
  split3  : same format, only 3 exemplars (less to imitate)
  split3x : split3, plus an explicit 2d x 1d line before each "times tens" product
  split3s : split3, but the final subtraction is split into tens then ones

Finding (frozen model, val): fewshot 53%, lite 83% but a*b-c ~0% - the 0.5B copies the
shape of inner splits (84*7 = 560+28, 69+90 = 159) with wrong digits. So split/split3
split ONLY the 2d x 2d product and keep every other step a single line.
"""
from __future__ import annotations

STARTER_SYSTEM = "You are a helpful assistant."
STARTER_USER = (
    "Solve the following arithmetic problem. Show brief work, then give the answer "
    "on a separate final line in the form 'FINAL: <integer>'.\n\nProblem: {expr}"
)

RULES_SYSTEM = """You solve integer arithmetic exactly.
Rules:
- Parentheses first, then multiplication, then addition and subtraction.
- One short calculation per line. No words.
- Two-digit times one-digit: split into tens and ones, e.g. 84 * 7 = 560 + 28 = 588.
- Two-digit times two-digit: multiply by the tens digit, then by the ones digit, then add.
- The last line must be: FINAL: <integer>"""

USER_TMPL = "Compute: {expr}"

# (train id, expression, trace)  -- every step split up
FEWSHOT_FULL = [
    ("train_0003", "69 + 92",
     "69 + 90 = 159\n159 + 2 = 161\nFINAL: 161"),
    ("train_0045", "55 - 38",
     "55 - 30 = 25\n25 - 8 = 17\nFINAL: 17"),
    ("train_0032", "84 * 7",
     "84 * 7 = 560 + 28 = 588\nFINAL: 588"),
    ("train_0014", "13 + 7 * 8",
     "7 * 8 = 56\n13 + 50 = 63\n63 + 6 = 69\nFINAL: 69"),
    ("train_0019", "(36 - 17) * 4",
     "36 - 10 = 26\n26 - 7 = 19\n19 * 4 = 40 + 36 = 76\nFINAL: 76"),
    ("train_0005", "76 * 92 - 36",
     "76 * 9 = 630 + 54 = 684\n76 * 90 = 6840\n76 * 2 = 140 + 12 = 152\n"
     "6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"),
]

# only multiplications split up
FEWSHOT_LITE = [
    ("train_0003", "69 + 92", "69 + 92 = 161\nFINAL: 161"),
    ("train_0045", "55 - 38", "55 - 38 = 17\nFINAL: 17"),
    ("train_0032", "84 * 7", "84 * 7 = 560 + 28 = 588\nFINAL: 588"),
    ("train_0014", "13 + 7 * 8", "7 * 8 = 56\n13 + 56 = 69\nFINAL: 69"),
    ("train_0019", "(36 - 17) * 4", "36 - 17 = 19\n19 * 4 = 40 + 36 = 76\nFINAL: 76"),
    ("train_0005", "76 * 92 - 36",
     "76 * 9 = 630 + 54 = 684\n76 * 90 = 6840\n76 * 2 = 140 + 12 = 152\n"
     "6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"),
]

# 2-digit x 2-digit split only; every other step is one line
SPLIT_SYSTEM = """You solve integer arithmetic exactly.
Rules:
- Parentheses first, then multiplication, then addition and subtraction.
- One short calculation per line. No words.
- Two-digit times two-digit: split the second number into tens and ones, e.g.
  76 * 92 = 76 * 90 + 76 * 2, then compute each part and add.
- The last line must be: FINAL: <integer>"""

FEWSHOT_SPLIT = [
    ("train_0003", "69 + 92", "69 + 92 = 161\nFINAL: 161"),
    ("train_0045", "55 - 38", "55 - 38 = 17\nFINAL: 17"),
    ("train_0032", "84 * 7", "84 * 7 = 588\nFINAL: 588"),
    ("train_0014", "13 + 7 * 8", "7 * 8 = 56\n13 + 56 = 69\nFINAL: 69"),
    ("train_0019", "(36 - 17) * 4", "36 - 17 = 19\n19 * 4 = 76\nFINAL: 76"),
    ("train_0005", "76 * 92 - 36",
     "76 * 92 = 76 * 90 + 76 * 2\n76 * 90 = 6840\n76 * 2 = 152\n"
     "6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"),
]
FEWSHOT_SPLIT3 = [FEWSHOT_SPLIT[1], FEWSHOT_SPLIT[3], FEWSHOT_SPLIT[5]]

# split3x: like split3, but the "times tens" product goes through the 2d x 1d step first
# (split3 + GRPO still slipped on 57 * 70 = 4090, while 57 * 7 is ~100%)
FEWSHOT_SPLIT3X = [FEWSHOT_SPLIT[1], FEWSHOT_SPLIT[3],
    ("train_0005", "76 * 92 - 36",
     "76 * 92 = 76 * 90 + 76 * 2\n76 * 9 = 684\n76 * 90 = 6840\n76 * 2 = 152\n"
     "6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956")]

# split3s: like split3, but the FINAL subtraction (4-digit minus 2-digit) is split into tens then ones.
# A-400's remaining errors were mostly that step, usually off by exactly 100 (2236 - 32 = 2104).
FEWSHOT_SPLIT3S = [FEWSHOT_SPLIT[1], FEWSHOT_SPLIT[3],
    ("train_0005", "76 * 92 - 36",
     "76 * 92 = 76 * 90 + 76 * 2\n76 * 90 = 6840\n76 * 2 = 152\n"
     "6840 + 152 = 6992\n6992 - 30 = 6962\n6962 - 6 = 6956\nFINAL: 6956")]

PROMPTS = ("starter", "rules", "fewshot", "lite", "split", "split3", "split3x", "split3s")
EXEMPLAR_IDS = {i for shots in (FEWSHOT_FULL, FEWSHOT_LITE, FEWSHOT_SPLIT) for i, _, _ in shots}


def build_messages(expr: str, prompt: str) -> list[dict]:
    """Chat messages for one question. Input is the expression string only."""
    expr = expr.strip()
    if prompt == "starter":
        return [{"role": "system", "content": STARTER_SYSTEM},
                {"role": "user", "content": STARTER_USER.format(expr=expr)}]
    split = prompt in ("split", "split3", "split3x", "split3s")
    msgs = [{"role": "system", "content": SPLIT_SYSTEM if split else RULES_SYSTEM}]
    if prompt in ("fewshot", "lite", "split", "split3", "split3x", "split3s"):
        shots = {"fewshot": FEWSHOT_FULL, "lite": FEWSHOT_LITE,
                 "split": FEWSHOT_SPLIT, "split3": FEWSHOT_SPLIT3, "split3x": FEWSHOT_SPLIT3X, "split3s": FEWSHOT_SPLIT3S}[prompt]
        for _, q, a in shots:
            msgs.append({"role": "user", "content": USER_TMPL.format(expr=q)})
            msgs.append({"role": "assistant", "content": a})
    elif prompt != "rules":
        raise ValueError(f"unknown prompt '{prompt}', choose from {PROMPTS}")
    msgs.append({"role": "user", "content": USER_TMPL.format(expr=expr)})
    return msgs


def render(tokenizer, expr: str, prompt: str) -> str:
    """Prompt text with Qwen chat template + assistant generation header."""
    return tokenizer.apply_chat_template(build_messages(expr, prompt), tokenize=False,
                                         add_generation_prompt=True)
