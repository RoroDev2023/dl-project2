"""Offline checks (no GPU, no model download needed).

python selfcheck.py

- few-shot exemplars come from train.csv and every written step is correct
- prompts never contain row ids / difficulty labels
- parser + reward edge cases
- exact trainable-param count of every LoRA preset on a meta-device Qwen2.5-0.5B
"""
import re

from common import (cmp_ok, strip_cmp, rev_ok, clean_line, LORA_PRESETS, PARAM_CAP, build_lora_config, build_reward_funcs, load_split,
                    parse_final, reward_correct, reward_format, make_length_penalty)
from prompts import FEWSHOT_FULL, FEWSHOT_LITE, FEWSHOT_SPLIT, FEWSHOT_SPLIT3X, FEWSHOT_SPLIT3S, PROMPTS, build_messages


def check_exemplars():
    train = {r["id"]: r for r in load_split("train")}
    for shots in (FEWSHOT_FULL, FEWSHOT_LITE, FEWSHOT_SPLIT, FEWSHOT_SPLIT3X, FEWSHOT_SPLIT3S):
        for rid, expr, trace in shots:
            assert rid in train and train[rid]["expression"] == expr, (rid, expr)
            assert parse_final(trace) == train[rid]["answer"], (rid, trace)
            for line in trace.splitlines()[:-1]:          # every "x = y = z" chain must hold
                parts = [p.strip() for p in line.split("=")]
                vals = [eval(p, {"__builtins__": {}}) for p in parts]   # test-time check only
                assert len(set(vals)) == 1, (rid, line, vals)
    from prompts import EXEMPLAR_SETS
    for name, (_, shots) in EXEMPLAR_SETS.items():
        for rid, expr, trace in shots:
            assert rid in train and train[rid]["expression"] == expr, (name, rid)
            assert parse_final(trace) == train[rid]["answer"], (name, rid)
            for line in trace.splitlines()[:-1]:
                assert cmp_ok(line) in (None, True), (name, rid, "bad comparison", line)
                assert rev_ok(line) in (None, True), (name, rid, "bad reversal", line)
                vals = [eval(p.strip(), {"__builtins__": {}}) for p in clean_line(line).split("=")]
                assert len(set(vals)) == 1, (name, rid, line)
    print("ok  exemplars: from train, all steps correct")


def check_prompts():
    for split in ("validation", "test"):
        for r in load_split(split)[:50]:
            for p in PROMPTS:
                text = str(build_messages(r["expression"], p))
                assert r["id"] not in text and r["difficulty"] not in text.lower().split()
    print("ok  prompts: no id / difficulty leakage")


def check_parser_rewards():
    cases = {"43 - 17 = 26\n26 * 6 = 156\nFINAL: 156": 156,
             "FINAL: 12\nFINAL: 13": 13, "FINAL:-5": -5, "FINAL: 1,234": 1,
             "the answer is 156": None, "": None, "FINAL: abc": None}
    for t, want in cases.items():
        assert parse_final(t) == want, (t, parse_final(t), want)
    comps = ["x\nFINAL: 156", "FINAL: 155", "no answer"]
    ans = [156, 156, 156]
    assert reward_correct(None, comps, ans) == [1.0, 0.0, 0.0]
    assert reward_format(None, comps, ans) == [0.0, 0.1, 0.0]
    lp = make_length_penalty()
    pen = lp(None, ["FINAL: 1", "x" * 10, "FINAL: 1\nmore text"], completion_ids=[[0] * 20, [0] * 128, [0] * 20])
    assert pen[0] == 0.0 and pen[1] < -0.3 and pen[2] < 0, pen
    conv = [[{"role": "assistant", "content": "FINAL: 7"}]]
    assert reward_correct(None, conv, [7]) == [1.0]
    for name in ("starter", "binary", "shaped"):
        build_reward_funcs(name)
    assert cmp_ok("6992 - 36 (92 >= 36) = 6956") is True and cmp_ok("2236 - 32 (36 < 32) = 2104") is False
    assert cmp_ok("1925 - 25 (25 >= 25) = 1900") is True and cmp_ok("4964 - 66 (64 < 66) = 4898") is True
    assert strip_cmp("6992 - 36 (92 >= 36) = 6956") == "6992 - 36 = 6956"
    assert rev_ok("6992 - 36 = ~6596 = 6956") is True and rev_ok("76 * 90 = ~0486 = 6480") is False
    assert clean_line("76 * 90 = ~0486 = 6840") == "76 * 90 = 6840"
    assert parse_final("6992 - 36 = ~6596 = 6956\nFINAL: 6956") == 6956
    assert parse_final("6992 - 36 (92 >= 36) = 6956\nFINAL: 6956") == 6956
    print("ok  parser + rewards")


def check_lora_counts():
    import torch
    from peft import get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                      num_attention_heads=14, num_key_value_heads=2, vocab_size=151936,
                      tie_word_embeddings=True, max_position_embeddings=32768)
    for name, p in LORA_PRESETS.items():
        with torch.device("meta"):
            m = Qwen2ForCausalLM(cfg)
        pm = get_peft_model(m, build_lora_config(name))
        n = sum(x.numel() for x in pm.parameters() if x.requires_grad)
        flag = "ok " if (n == p["expect"] and n <= PARAM_CAP) else "BAD"
        print(f"{flag} lora {name:<15} trainable={n:>9,}  (expected {p['expect']:,})")
        assert n == p["expect"] and n <= PARAM_CAP


if __name__ == "__main__":
    check_exemplars()
    check_prompts()
    check_parser_rewards()
    check_lora_counts()
    print("\nall checks passed")
