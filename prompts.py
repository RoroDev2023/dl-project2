"""Fixed prompt templates. The prompt depends ONLY on the expression text
(never on row id or difficulty label), as the competition rules require.

Few-shot exemplars are written out by hand as fixed text and all come from
train.csv (ids noted below). Nothing here computes arithmetic at inference.

Variants (pick with --prompt):
  starter : plain instruction, approximates the course starter prompt
  rules   : system rules for a step-by-step format, zero-shot
  fewshot : rules + 6 exemplars (one per question type), every step split up
  lite    : rules + 6 exemplars, only multiplications split up (shorter traces)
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

PROMPTS = ("starter", "rules", "fewshot", "lite")
EXEMPLAR_IDS = {i for i, _, _ in FEWSHOT_FULL} | {i for i, _, _ in FEWSHOT_LITE}


def build_messages(expr: str, prompt: str) -> list[dict]:
    """Chat messages for one question. Input is the expression string only."""
    expr = expr.strip()
    if prompt == "starter":
        return [{"role": "system", "content": STARTER_SYSTEM},
                {"role": "user", "content": STARTER_USER.format(expr=expr)}]
    msgs = [{"role": "system", "content": RULES_SYSTEM}]
    if prompt in ("fewshot", "lite"):
        shots = FEWSHOT_FULL if prompt == "fewshot" else FEWSHOT_LITE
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
