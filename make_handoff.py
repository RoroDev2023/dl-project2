"""Collect what the report needs for sub_mlpqv2_s42_350 and sftgrpo_s42_400 into handoff/.
Run from $SCRATCH/dl-project2:  python make_handoff.py
"""
import json, shutil, subprocess
from pathlib import Path

OUT = Path("handoff"); OUT.mkdir(exist_ok=True)

MODELS = {
    "sub_mlpqv2_s42_350.csv (GRPO only, mlp_r2_qv_r2, seed 42, checkpoint 350)": {
        "run": "runs/t4_mlpqv2_s42",
        "val": ["runs/cl_audit/s42350_A100_bf16/validation/summary.json",
                "runs/t4_mlpqv2_s42/eval/checkpoint-350/summary.json"],
        "adapter": "final_adapters/mlpqv2_s42_350",
    },
    "sftgrpo_s42_400.csv (SFT -> GRPO, attn_r7, seed 42, checkpoint 400)": {
        "run": "runs/cl_sftgrpo_s42",
        "val": ["runs/cl_sftgrpo_s42/eval/checkpoint-400/summary.json"],
        "adapter": "runs/cl_sftgrpo_s42/checkpoint-400",
        "sft": "runs/cl_sft",
    },
}


def first(paths):
    for p in paths:
        if Path(p).exists():
            return p, json.load(open(p))
    return None, None


def acc_line(s):
    d = s["by_difficulty"]
    n = s["n"]
    return (f"{s['overall']*100:.2f}% ({round(s['overall']*n)}/{n}) | easy {d['easy']*100:.1f}% | "
            f"medium {d['medium']*100:.1f}% | hard {d['hard']*100:.1f}% | wrong {s['n_wrong']}")


def wrong_ids(summary_path):
    pred = Path(summary_path).parent / "predictions.csv"
    if not pred.exists():
        return "?"
    import csv
    return ", ".join(r["id"] for r in csv.DictReader(open(pred)) if r["correct"] != "True")


lines = ["# Handoff: numbers for the report", ""]
for name, m in MODELS.items():
    lines += [f"## {name}", ""]
    vp, vs = first(m["val"])
    lines.append(f"- Validation (greedy, bf16, split3 prompt): {acc_line(vs) if vs else 'NOT FOUND'}")
    if vs:
        lines.append(f"  - wrong ids: {wrong_ids(vp)}  (source: {vp}; device: {vs.get('device', 'A100 bf16')})")
    rc = Path(m["run"]) / "run_config.json"
    if rc.exists():
        c = json.load(open(rc))
        a = c["args"]
        lines.append(f"- GRPO training: {c.get('train_minutes')} min on {c.get('gpu')} (NYU Torch HPC, partition a100_tandon)")
        lines.append(f"  - lora={a.get('lora')} init_adapter={a.get('init_adapter')} prompt={a.get('prompt')} G={a.get('G')} "
                     f"T={a.get('temperature')} lr={a.get('lr')} max_steps={a.get('max_steps')} seed={a.get('seed')} "
                     f"reward={a.get('reward')} max_completion_length={a.get('max_completion_length')} "
                     f"trainable_params={c.get('trainable_params'):,}")
    else:
        lines.append(f"- GRPO training: run_config.json not found in {m['run']}")
    if "sft" in m:
        sp, ss = first([f"{m['sft']}/eval/final/summary.json"])
        lines.append(f"- SFT-only validation (before GRPO): {acc_line(ss) if ss else 'NOT FOUND'}")
        sc = Path(m["sft"]) / "run_config.json"
        if sc.exists():
            c = json.load(open(sc))
            a = c["args"]
            rt = [h for h in c.get("log", []) if "train_runtime" in h]
            mins = f"{rt[-1]['train_runtime']/60:.1f} min" if rt else "?"
            lines.append(f"- SFT recipe (confirmed from run_config): samples={a.get('samples')} lora={a.get('lora')} "
                         f"epochs={a.get('epochs')} lr={a.get('lr')} bs={a.get('bs')} prompt={a.get('prompt')} "
                         f"seed={a.get('seed')} examples={c.get('examples')} -> SFT time {mins} on A100")
    # adapter copy
    src = Path(m["adapter"])
    dst = OUT / "adapters" / src.parts[-2] / src.parts[-1] if src.parts[0] == "runs" else OUT / "adapters" / src.name
    if (src / "adapter_model.safetensors").exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*", "*.pth"))
        lines.append(f"- Adapter: copied {src} -> {dst}")
    else:
        lines.append(f"- Adapter: NOT FOUND at {src}")
    # reward log + plot
    log = Path(m["run"]) / "log.jsonl"
    if log.exists():
        shutil.copy(log, OUT / f"{Path(m['run']).name}_log.jsonl")
        lines.append(f"- Reward log: handoff/{Path(m['run']).name}_log.jsonl")
    lines.append("")

if Path("runs/cl_sft/final/adapter_model.safetensors").exists():
    shutil.copytree("runs/cl_sft/final", OUT / "adapters/cl_sft_2ep_final", dirs_exist_ok=True)
    lines.append("SFT-only adapter (start point of sftgrpo): handoff/adapters/cl_sft_2ep_final")

runs = [m["run"] for m in MODELS.values() if (Path(m["run"]) / "log.jsonl").exists()]
if runs:
    r = subprocess.run(["python", "plot_training.py", "--runs", *runs, "--labels", "GRPO_mlpqv2_s42", "SFT_GRPO_s42",
                        "--out", str(OUT / "reward_plots.png")], capture_output=True, text=True)
    lines.append("Reward plot: handoff/reward_plots.png" if r.returncode == 0 else f"Plot failed: {r.stderr[-300:]}")

(OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
