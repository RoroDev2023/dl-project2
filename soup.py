"""Average several LoRA checkpoints of the SAME run into one adapter ("model soup").

Result has exactly the same shapes / param count as one checkpoint -> still a single
model under the 1M cap, used with a single greedy completion.

  python soup.py --ckpts runs/sweep_A_attn7/checkpoint-300 runs/sweep_A_attn7/checkpoint-350 \
                         runs/sweep_A_attn7/checkpoint-400 --out runs/soups/A_300_400 --mode svd

--mode naive : average A and B matrices separately (cheap, a heuristic since avg(B)avg(A) != avg(BA))
--mode svd   : average the actual weight updates dW = B @ A, then truncate back to rank r with SVD
               (exact best rank-r approximation of the averaged update; recommended)
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="svd", choices=["naive", "svd"])
    ap.add_argument("--weights", nargs="*", type=float, help="optional per-ckpt weights")
    a = ap.parse_args()

    cfgs = [json.load(open(Path(c) / "adapter_config.json")) for c in a.ckpts]
    for c in cfgs[1:]:
        assert c["r"] == cfgs[0]["r"] and c["target_modules"] == cfgs[0]["target_modules"] \
            and c.get("rank_pattern") == cfgs[0].get("rank_pattern"), "checkpoints must share LoRA config"
    sds = [load_file(str(Path(c) / "adapter_model.safetensors")) for c in a.ckpts]
    keys = list(sds[0].keys())
    assert all(set(sd) == set(keys) for sd in sds)
    w = torch.tensor(a.weights or [1.0] * len(sds), dtype=torch.float64)
    w = w / w.sum()

    out = {}
    if a.mode == "naive":
        for k in keys:
            out[k] = sum(wi * sd[k].double() for wi, sd in zip(w, sds)).to(sds[0][k].dtype)
    else:
        pairs = defaultdict(dict)                    # module prefix -> {"A": key, "B": key}
        for k in keys:
            if ".lora_A." in k:
                pairs[k.replace(".lora_A.", ".lora_X.")]["A"] = k
            elif ".lora_B." in k:
                pairs[k.replace(".lora_B.", ".lora_X.")]["B"] = k
            else:
                out[k] = sds[0][k]
        trunc = []
        for p, d in pairs.items():
            ka, kb = d["A"], d["B"]
            r = sds[0][ka].shape[0]
            dW = sum(wi * (sd[kb].double() @ sd[ka].double()) for wi, sd in zip(w, sds))
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            trunc.append(float(S[r:].norm() / (S.norm() + 1e-30)))
            s = S[:r].sqrt()
            out[kb] = (U[:, :r] * s).to(sds[0][kb].dtype).contiguous()
            out[ka] = (s[:, None] * Vh[:r]).to(sds[0][ka].dtype).contiguous()

    info = {}
    if a.mode == "svd":
        info = {"trunc_err_mean": sum(trunc) / len(trunc), "trunc_err_max": max(trunc)}
        print(f"rank-r truncation error of averaged update: mean {info['trunc_err_mean']:.3f}, "
              f"max {info['trunc_err_max']:.3f}  (small = checkpoints agree; > ~0.3 = soup likely bad)")
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    save_file(out, str(o / "adapter_model.safetensors"))
    shutil.copy(Path(a.ckpts[0]) / "adapter_config.json", o / "adapter_config.json")
    n = sum(t.numel() for k, t in out.items() if "lora_" in k)
    json.dump({"ckpts": a.ckpts, "mode": a.mode, "weights": w.tolist(), "lora_params": n, **info},
              open(o / "soup.json", "w"), indent=2)
    print(f"soup ({a.mode}) of {len(a.ckpts)} ckpts -> {o}   lora params {n:,}")


if __name__ == "__main__":
    main()
