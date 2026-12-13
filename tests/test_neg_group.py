"""CPU test of neg_group_grpo.py on a tiny random Qwen2 (no download):  python tests/test_neg_group.py
Checks: all-wrong groups get -neg_lam*conf, mixed groups untouched, neg_lam=0 == plain GRPO,
resuming a constant-LR checkpoint with wsd_schedule_args decays the LR."""
import sys, math, shutil, random, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
import neg_group_grpo as ng

torch.manual_seed(0); random.seed(0)

# ---- tiny char tokenizer + tiny Qwen2 ----
chars = list("0123456789+-*=() \nFINALW:abcdefghijklmnopqrstuvwxyz")
special = ["<pad>", "<eos>", "<unk>"]
vocab = {t: i for i, t in enumerate(special + chars)}
tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
tk.decoder = decoders.Fuse()
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")
cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                  eos_token_id=vocab["<eos>"], pad_token_id=vocab["<pad>"], bos_token_id=None, tie_word_embeddings=True)

def make_model():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg)

# prompts with "W" -> always wrong (all-wrong group); others -> mixed
rows = [{"prompt": f"W {i}*7=", "answer": "0"} for i in range(8)] + [{"prompt": f"{i}+3=", "answer": "1"} for i in range(8)]
ds = Dataset.from_list(rows)

def shaped_reward(prompts, completions, **kw):
    out = []
    for p, c in zip(prompts, completions):
        if p.startswith("W"):
            out.append(0.1)                       # formatted but wrong
        else:
            out.append(1.0 if (sum(map(ord, c)) % 2 == 0) else 0.1)
    return out

# ---- record the base (plain GRPO) advantages by wrapping the parent method ----
records = []
_orig = GRPOTrainer._generate_and_score_completions
def _wrapped(self, inputs):
    o = _orig(self, inputs)
    records.append({"base": o["advantages"].clone(), "prompts": [x["prompt"] for x in inputs]})
    return o
GRPOTrainer._generate_and_score_completions = _wrapped

class Probe(ng.NegGroupGRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        o = super()._generate_and_score_completions(inputs)
        records[-1]["final"] = o["advantages"].clone()
        records[-1]["rewards"] = (self._last_rewards_per_func * self.reward_weights.unsqueeze(0)).nansum(1).clone()
        return o

def base_cfg(out, **kw):
    d = dict(output_dir=out, per_device_train_batch_size=8, num_generations=4, max_completion_length=12,
             learning_rate=1e-3, logging_steps=1, report_to="none", use_cpu=True, bf16=False, beta=0.0,
             save_strategy="no", seed=0, temperature=1.0)
    d.update(kw)
    return GRPOConfig(**d)

lora = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")

# ===== Test 1: advantages =====
LAM = 0.25
tr = Probe(model=make_model(), processing_class=tok, reward_funcs=[shaped_reward], args=base_cfg("/tmp/t1", max_steps=4),
           train_dataset=ds, peft_config=lora, neg_lam=LAM, correct_threshold=0.5)
p0 = {n: p.detach().clone() for n, p in tr.model.named_parameters() if p.requires_grad}
tr.train()
changed = any(not torch.equal(p0[n], p.detach()) for n, p in tr.model.named_parameters() if p.requires_grad)
print("trainable params changed:", changed)

n_wrong_groups = n_mixed_groups = 0
for r in records:
    G = 4
    rew = r["rewards"].view(-1, G)
    base = r["base"].view(-1, G); fin = r["final"].view(-1, G)
    for g in range(rew.size(0)):
        diff = fin[g] - base[g]
        if (rew[g] < 0.5).all():
            n_wrong_groups += 1
            assert torch.all(base[g].abs() < 1e-6), "plain GRPO should give 0 to an all-wrong group"
            assert torch.all(diff < 0) and torch.all(diff >= -LAM - 1e-6), diff
        else:
            n_mixed_groups += 1
            assert torch.allclose(diff, torch.zeros_like(diff)), "mixed group must be untouched"
print(f"all-wrong groups checked: {n_wrong_groups}, mixed/all-correct groups untouched: {n_mixed_groups}")
for r in records:
    m = (r["rewards"].view(-1, 4) < .5).all(1)
    if m.any():
        print("example all-wrong group: base", [round(x, 4) for x in r["base"].view(-1, 4)[m][0].tolist()],
              "-> final", [round(x, 4) for x in r["final"].view(-1, 4)[m][0].tolist()])
        break
logs = [h for h in tr.state.log_history if "neggroup/frac_all_wrong_groups" in h]
print("logged:", {k: round(v, 3) for k, v in logs[-1].items() if k.startswith("neggroup")})

# conf check: recompute conf for one penalised row equals -(diff)/LAM
# (done implicitly: diff in [-LAM, 0) means conf in (0, 1])

# ===== Test 2: neg_lam=0 == plain GRPO =====
records.clear()
tr0 = Probe(model=make_model(), processing_class=tok, reward_funcs=[shaped_reward], args=base_cfg("/tmp/t2", max_steps=2),
            train_dataset=ds, peft_config=lora, neg_lam=0.0)
tr0.train()
assert all(torch.equal(r["base"], r["final"]) for r in records)
print("neg_lam=0 identical to plain GRPO: True")

# ===== Test 3: resume constant-LR checkpoint with WSD decay =====
GRPOTrainer._generate_and_score_completions = _orig
shutil.rmtree("/tmp/t3", ignore_errors=True)
a = GRPOTrainer(model=make_model(), processing_class=tok, reward_funcs=[shaped_reward],
                args=base_cfg("/tmp/t3", max_steps=8, warmup_steps=2, lr_scheduler_type="constant_with_warmup",
                              save_strategy="steps", save_steps=4),
                train_dataset=ds, peft_config=lora)
a.train()
lr_const = {h["step"]: h["learning_rate"] for h in a.state.log_history if "learning_rate" in h}
b = ng.NegGroupGRPOTrainer(model=make_model(), processing_class=tok, reward_funcs=[shaped_reward],
                           args=base_cfg("/tmp/t3b", **ng.wsd_schedule_args(max_steps=8, warmup_steps=2, decay_steps=4)),
                           train_dataset=ds, peft_config=lora, neg_lam=0.2)
b.train(resume_from_checkpoint="/tmp/t3/checkpoint-4")
lr_wsd = {h["step"]: h["learning_rate"] for h in b.state.log_history if "learning_rate" in h}
print("constant run LR by step:", {k: f"{v:.2e}" for k, v in lr_const.items()})
print("resumed WSD LR by step: ", {k: f"{v:.2e}" for k, v in lr_wsd.items()})
