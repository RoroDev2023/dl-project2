"""Generation backends used by evaluate.py and passrate.py.

hf   : plain transformers generate(). Slowest, most portable (Colab T4 ok). Use for
       the FINAL reported numbers + Kaggle submission so the TAs can rerun it anywhere.
vllm : much faster (prefix caching shares the few-shot prompt). Use for prompt search
       and pass-rate sampling. Adapter is merged into the base weights first.

IMPORTANT: Qwen2.5-Instruct's generation_config.json ships sampling defaults
(temperature/top_p/top_k and a repetition_penalty > 1). We always pass an explicit
config with repetition_penalty=1.0, so "greedy" really is pure greedy - same as what
TRL uses during GRPO rollouts.
"""
from __future__ import annotations

import os
import tempfile

import torch

from common import BASE_MODEL, MAX_NEW_TOKENS


def pick_dtype(name: str = "auto") -> torch.dtype:
    """'auto': bf16 only where the GPU runs it natively (compute capability >= 8: A100, L40S, A10, RTX 30xx+).
    T4 / V100 -> fp32, not fp16: is_bf16_supported() can report True there via emulation, and fp16 can
    overflow. fp32 is the closest stand-in for our bf16 numbers."""
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def describe_device() -> str:
    """One line saying where a result was produced (greedy text can change with GPU / dtype / batch size)."""
    if not torch.cuda.is_available():
        return f"cpu | torch {torch.__version__}"
    cc = torch.cuda.get_device_capability()
    return f"{torch.cuda.get_device_name()} (cc {cc[0]}.{cc[1]}) | torch {torch.__version__}"


def load_tokenizer(base: str = BASE_MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class HFGen:
    def __init__(self, base: str = BASE_MODEL, adapter: str | None = None, dtype: str = "auto"):
        from transformers import AutoModelForCausalLM
        self.dtype = pick_dtype(dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = load_tokenizer(base)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=self.dtype)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)   # unmerged = same math as training
        self.model = model.to(self.device).eval()
        gc = getattr(self.model, "generation_config", None)
        eos = getattr(gc, "eos_token_id", None) if gc is not None else None
        eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
        self.stop_ids = sorted(set(eos) | {self.tok.eos_token_id})

    @torch.no_grad()
    def generate(self, prompts: list[str], n: int = 1, temperature: float = 0.0,
                 max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = 64, seed: int = 0):
        """Returns one list per prompt of n dicts: {text, n_tokens, truncated}."""
        from transformers import GenerationConfig
        greedy = temperature <= 0
        cfg = GenerationConfig(
            do_sample=not greedy, temperature=None if greedy else temperature,
            top_p=None if greedy else 1.0, top_k=None if greedy else 0,
            repetition_penalty=1.0, max_new_tokens=max_new_tokens,
            num_return_sequences=n, pad_token_id=self.tok.pad_token_id, eos_token_id=self.stop_ids,
        )
        torch.manual_seed(seed)
        per_batch = max(1, batch_size // n)
        out = []
        for i in range(0, len(prompts), per_batch):
            chunk = prompts[i:i + per_batch]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            gen = self.model.generate(**enc, generation_config=cfg)
            new = gen[:, enc["input_ids"].shape[1]:].tolist()
            for j in range(len(chunk)):
                group = []
                for ids in new[j * n:(j + 1) * n]:
                    cut = next((k for k, t in enumerate(ids) if t in self.stop_ids), None)
                    body = ids if cut is None else ids[:cut]
                    group.append({"text": self.tok.decode(body, skip_special_tokens=True),
                                  "n_tokens": len(body), "truncated": cut is None})
                out.append(group)
            print(f"\r  generated {min(i + per_batch, len(prompts))}/{len(prompts)}", end="", flush=True)
        print()
        return out


class VLLMGen:
    def __init__(self, base: str = BASE_MODEL, adapter: str | None = None, dtype: str = "auto",
                 gpu_mem: float = 0.85, seed: int = 0):
        from vllm import LLM
        self.tok = load_tokenizer(base)
        torch_dtype = pick_dtype(dtype)
        path = base
        if adapter:
            path = merge_adapter(base, adapter, torch_dtype)
        kw = dict(model=path, tokenizer=base, dtype=str(torch_dtype).replace("torch.", ""),
                  gpu_memory_utilization=gpu_mem, seed=seed, enable_prefix_caching=True,
                  max_model_len=2048)
        try:
            self.llm = LLM(generation_config="vllm", **kw)   # ignore Qwen's sampling defaults
        except TypeError:
            self.llm = LLM(**kw)
        self.seed = seed

    def generate(self, prompts: list[str], n: int = 1, temperature: float = 0.0,
                 max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = 0, seed: int | None = None):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=max(0.0, temperature), top_p=1.0,
                            repetition_penalty=1.0, max_tokens=max_new_tokens,
                            seed=self.seed if seed is None else seed)
        res = self.llm.generate(prompts, sp)
        return [[{"text": c.text, "n_tokens": len(c.token_ids),
                  "truncated": c.finish_reason == "length"} for c in r.outputs] for r in res]


def merge_adapter(base: str, adapter: str, dtype: torch.dtype) -> str:
    """Merge LoRA into base weights and save to a temp dir (for vLLM)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    import hashlib
    ap = os.path.abspath(adapter)
    stamp = str(os.path.getmtime(os.path.join(ap, "adapter_model.safetensors")))
    key = hashlib.sha1((ap + stamp + str(dtype)).encode()).hexdigest()[:12]
    out = os.path.join(tempfile.gettempdir(), f"merged_{key}")
    if not os.path.exists(os.path.join(out, "config.json")):
        m = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
        m.save_pretrained(out)
    return out


def make_generator(backend: str, adapter: str | None, dtype: str, seed: int = 0, base: str = BASE_MODEL):
    if backend == "vllm":
        return VLLMGen(base=base, adapter=adapter, dtype=dtype, seed=seed)
    if backend == "hf":
        return HFGen(base=base, adapter=adapter, dtype=dtype)
    raise ValueError(backend)
