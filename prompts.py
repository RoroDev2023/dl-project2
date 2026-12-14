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


# ---------------------------------------------------------------- exemplar-set variants (Dec 13)
# A-400's remaining errors are almost all the HUNDREDS digit in "X - c" (borrow when it shouldn't,
# or not when it should). In train, 175/300 a*b-c questions need that borrow, but split3's only hard
# exemplar (6992 - 36) does not. These variants keep split3's exact format (no extra lines) and only
# change WHICH train questions are shown, or add one rule sentence.
EX_SUB = FEWSHOT_SPLIT[1]          # 55 - 38
EX_ORD = FEWSHOT_SPLIT[3]          # 13 + 7 * 8
EX_NOB = FEWSHOT_SPLIT[5]          # 76 * 92 - 36   (no hundreds borrow)
EX_B1 = ("train_0142", "59 * 63 - 54",   # 17 < 54 -> hundreds drop
         "59 * 63 = 59 * 60 + 59 * 3\n59 * 60 = 3540\n59 * 3 = 177\n"
         "3540 + 177 = 3717\n3717 - 54 = 3663\nFINAL: 3663")
EX_B2 = ("train_0224", "68 * 78 - 82",   # 04 < 82 -> hundreds drop
         "68 * 78 = 68 * 70 + 68 * 8\n68 * 70 = 4760\n68 * 8 = 544\n"
         "4760 + 544 = 5304\n5304 - 82 = 5222\nFINAL: 5222")
BORROW_RULE = ("\n- Subtracting a two-digit number: the hundreds digit goes down by 1 ONLY if the "
               "last two digits are smaller than the number subtracted (5304 - 82 = 5222, 6992 - 36 = 6956).")

EXEMPLAR_SETS = {   # name: (system prompt, exemplars)
    "e_b1":        (SPLIT_SYSTEM, [EX_SUB, EX_ORD, EX_B1]),
    "e_b2":        (SPLIT_SYSTEM, [EX_SUB, EX_ORD, EX_B2]),
    "e_both":      (SPLIT_SYSTEM, [EX_SUB, EX_ORD, EX_NOB, EX_B1]),
    "e_both2":     (SPLIT_SYSTEM, [EX_SUB, EX_NOB, EX_B1]),
    "e_rule":      (SPLIT_SYSTEM + BORROW_RULE, [EX_SUB, EX_ORD, EX_NOB]),
    "e_both_rule": (SPLIT_SYSTEM + BORROW_RULE, [EX_SUB, EX_ORD, EX_NOB, EX_B1]),
}
PROMPTS = PROMPTS + tuple(EXEMPLAR_SETS)
EXEMPLAR_IDS |= {i for _, ex in EXEMPLAR_SETS.values() for i, _, _ in ex}


# ---------------------------------------------------------------- comparison-format variants (Dec 13, "c_*")
# Diagnosis (margin.py): A-400's errors are CONFIDENT mistakes on the hundreds digit when the last two
# digits of X and c are close (gap<=5: 22% error, gap>20: 0%). So the final subtraction line writes the
# exact 2-digit comparison first (no new lines):   6992 - 36 (92 >= 36) = 6956   |   3717 - 54 (17 < 54) = 3663
CMP_RULE = ("\n- Final subtraction of a two-digit number: first compare the last two digits with it, "
            "e.g. 6992 - 36 (92 >= 36) = 6956. If they are smaller (<), the hundreds digit goes down by 1, "
            "e.g. 3717 - 54 (17 < 54) = 3663.")
CX_NOB = ("train_0005", "76 * 92 - 36",
          "76 * 92 = 76 * 90 + 76 * 2\n76 * 90 = 6840\n76 * 2 = 152\n"
          "6840 + 152 = 6992\n6992 - 36 (92 >= 36) = 6956\nFINAL: 6956")
CX_B1 = ("train_0142", "59 * 63 - 54",
         "59 * 63 = 59 * 60 + 59 * 3\n59 * 60 = 3540\n59 * 3 = 177\n"
         "3540 + 177 = 3717\n3717 - 54 (17 < 54) = 3663\nFINAL: 3663")
CX_NEAR_NOB = ("train_0901", "77 * 89 - 49",          # 53 >= 49, gap 4
               "77 * 89 = 77 * 80 + 77 * 9\n77 * 80 = 6160\n77 * 9 = 693\n"
               "6160 + 693 = 6853\n6853 - 49 (53 >= 49) = 6804\nFINAL: 6804")
CX_NEAR_BOR = ("train_1311", "68 * 73 - 66",          # 64 < 66, gap 2
               "68 * 73 = 68 * 70 + 68 * 3\n68 * 70 = 4760\n68 * 3 = 204\n"
               "4760 + 204 = 4964\n4964 - 66 (64 < 66) = 4898\nFINAL: 4898")
EXEMPLAR_SETS.update({
    "c_one":         (SPLIT_SYSTEM + CMP_RULE, [EX_SUB, EX_ORD, CX_NOB]),
    "c_both":        (SPLIT_SYSTEM + CMP_RULE, [EX_SUB, EX_ORD, CX_NOB, CX_B1]),
    "c_near":        (SPLIT_SYSTEM + CMP_RULE, [EX_SUB, EX_ORD, CX_NEAR_NOB, CX_NEAR_BOR]),
    "c_near3":       (SPLIT_SYSTEM + CMP_RULE, [EX_SUB, CX_NEAR_NOB, CX_NEAR_BOR]),
    "c_near_norule": (SPLIT_SYSTEM, [EX_SUB, EX_ORD, CX_NEAR_NOB, CX_NEAR_BOR]),
})
PROMPTS = PROMPTS + ("c_one", "c_both", "c_near", "c_near3", "c_near_norule")
EXEMPLAR_IDS |= {i for _, ex in EXEMPLAR_SETS.values() for i, _, _ in ex}


# ---------------------------------------------------------------- swap-split and reversed-digit variants (Dec 13)
# s_*: split the number with the SMALLER ones digit (smaller one-digit product).
# r_*: on the two error-prone lines (times-tens product, final subtraction) write the result digits from the
#      ones place up first (carry/borrow order), marked "~", then the normal result:  6992 - 36 = ~6596 = 6956
SWAP_SYSTEM = SPLIT_SYSTEM.replace("split the second number into tens and ones",
                                   "split the number with the smaller ones digit into tens and ones")
assert SWAP_SYSTEM != SPLIT_SYSTEM
SX_SWAP = ("train_0558", "34 * 79 - 47",          # 4 < 9 -> split 34
           "34 * 79 = 79 * 30 + 79 * 4\n79 * 30 = 2370\n79 * 4 = 316\n"
           "2370 + 316 = 2686\n2686 - 47 = 2639\nFINAL: 2639")
REV_RULE = ("\n- For a product with a tens number and for the final subtraction, first write the result "
            "backwards after ~ (ones digit first), then the result: 76 * 90 = ~0486 = 6840, 6992 - 36 = ~6596 = 6956.")
RX_NOB = ("train_0005", "76 * 92 - 36",
          "76 * 92 = 76 * 90 + 76 * 2\n76 * 90 = ~0486 = 6840\n76 * 2 = 152\n"
          "6840 + 152 = 6992\n6992 - 36 = ~6596 = 6956\nFINAL: 6956")
RX_BOR = ("train_0224", "68 * 78 - 82",
          "68 * 78 = 68 * 70 + 68 * 8\n68 * 70 = ~0674 = 4760\n68 * 8 = 544\n"
          "4760 + 544 = 5304\n5304 - 82 = ~2225 = 5222\nFINAL: 5222")
EXEMPLAR_SETS.update({
    "s_swap":     (SWAP_SYSTEM, [EX_SUB, EX_ORD, EX_NOB, SX_SWAP]),
    "r_rev":      (SPLIT_SYSTEM + REV_RULE, [EX_SUB, EX_ORD, RX_NOB]),
    "r_rev_both": (SPLIT_SYSTEM + REV_RULE, [EX_SUB, EX_ORD, RX_NOB, RX_BOR]),
})
PROMPTS = PROMPTS + ("s_swap", "r_rev", "r_rev_both")
EXEMPLAR_IDS |= {i for _, ex in EXEMPLAR_SETS.values() for i, _, _ in ex}


def exemplar_ids(prompt: str) -> set:
    """Train ids shown inside this prompt (excluded when screening prompts on train)."""
    if prompt in EXEMPLAR_SETS:
        system, shots = EXEMPLAR_SETS[prompt]
        ids = {i for i, _, _ in shots}
        if BORROW_RULE in system:
            ids |= {"train_0224", "train_0005"}   # numbers quoted in the rule sentence
        if REV_RULE in system:
            ids |= {"train_0005"}                 # numbers quoted in the reversed-digit rule
        if CMP_RULE in system:
            ids |= {"train_0005", "train_0142"}   # numbers quoted in the comparison rule
        return ids
    shots = {"fewshot": FEWSHOT_FULL, "lite": FEWSHOT_LITE, "split": FEWSHOT_SPLIT,
             "split3": FEWSHOT_SPLIT3, "split3x": FEWSHOT_SPLIT3X, "split3s": FEWSHOT_SPLIT3S}.get(prompt, [])
    return {i for i, _, _ in shots}


def build_messages(expr: str, prompt: str) -> list[dict]:
    """Chat messages for one question. Input is the expression string only."""
    expr = expr.strip()
    if prompt in EXEMPLAR_SETS:
        system, shots = EXEMPLAR_SETS[prompt]
        msgs = [{"role": "system", "content": system}]
        for _, q, a in shots:
            msgs.append({"role": "user", "content": USER_TMPL.format(expr=q)})
            msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": USER_TMPL.format(expr=expr)})
        return msgs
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
