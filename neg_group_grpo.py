"""
neg_group_grpo.py -- two add-ons for train_grpo.py (tested with TRL 1.19.0, transformers 5.26.0, PEFT 0.22).

Exp 1  LR decay:   wsd_schedule_args(...) -> keyword args for GRPOConfig.
                   Warmup -> constant -> linear decay to 0. With warmup=10 and decay=100 over 400 steps it is
                   identical to the A run up to step 300, so you can resume A-300 and only the last 100 steps change.

Exp 2  Negative groups:  NegGroupGRPOTrainer, a drop-in subclass of trl.GRPOTrainer.
                   Plain GRPO gives an all-wrong group zero advantage, so a confidently wrong answer
                   (every sample makes the same mistake) teaches nothing. Here every wrong sample in an
                   all-wrong group gets an extra advantage of  -neg_lam * conf,  where conf is the
                   geometric-mean token probability of that completion under the current policy, so the
                   more confident the mistake, the bigger the push away from it.
                   Simplified from LENS (Feng et al. 2025, arXiv:2510.08696) and RL-ZVP
                   (Le et al. 2025, arXiv:2509.21880). Mixed groups are untouched (normal GRPO).
                   The reward is still answer-only: it reads the same reward your shaped reward already
                   returns, it does not check intermediate steps.

Usage (in train_grpo.py):
    from neg_group_grpo import NegGroupGRPOTrainer, wsd_schedule_args
    config = GRPOConfig(..., **wsd_schedule_args(max_steps=400, warmup_steps=10, decay_steps=100))
    trainer = NegGroupGRPOTrainer(model=..., args=config, reward_funcs=[shaped_reward], ...,
                                  neg_lam=0.2, correct_threshold=0.5)
    trainer.train()                                   # or trainer.train(resume_from_checkpoint=".../checkpoint-300")
"""

from __future__ import annotations

import torch
from trl import GRPOTrainer


# ----------------------------------------------------------------------------------------------------------
# Exp 1: warmup -> stable -> linear decay to 0
# ----------------------------------------------------------------------------------------------------------
def wsd_schedule_args(max_steps: int, warmup_steps: int = 10, decay_steps: int = 100, min_lr_ratio: float = 0.0):
    """Keyword args for GRPOConfig. Constant LR after warmup, then linear decay over the last `decay_steps`."""
    if warmup_steps + decay_steps > max_steps:
        raise ValueError("warmup_steps + decay_steps must be <= max_steps")
    return dict(
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={"num_decay_steps": decay_steps, "decay_type": "linear", "min_lr_ratio": min_lr_ratio},
    )


# ----------------------------------------------------------------------------------------------------------
# Exp 2: confidence-weighted penalty on all-wrong groups
# ----------------------------------------------------------------------------------------------------------
class NegGroupGRPOTrainer(GRPOTrainer):
    """
    neg_lam            size of the extra negative advantage (normal GRPO advantages are roughly in [-2.5, 2.5];
                       0.1-0.3 is a sensible range). neg_lam=0 reproduces plain GRPO exactly.
    correct_threshold  a completion counts as correct when its total (weighted) reward >= this value.
                       With the shaped reward (1.0 correct, 0.1 formatted-wrong, small length penalty) 0.5 is safe.
    conf_mode          "seq":  conf = exp(mean token log-prob) of the completion  (default)
                       "none": conf = 1 (constant penalty)
    neg_only_formatted if True, only penalise wrong samples whose reward > 0 (well-formatted but wrong).
                       Badly formatted ones are already pushed down by the format part of the reward.
    """

    def __init__(self, *args, neg_lam: float = 0.2, correct_threshold: float = 0.5, conf_mode: str = "seq",
                 neg_only_formatted: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if conf_mode not in ("seq", "none"):
            raise ValueError("conf_mode must be 'seq' or 'none'")
        self.neg_lam = float(neg_lam)
        self.correct_threshold = float(correct_threshold)
        self.conf_mode = conf_mode
        self.neg_only_formatted = bool(neg_only_formatted)
        self._last_rewards_per_func = None
        if self.multi_objective_aggregation != "sum_then_normalize":
            raise ValueError("NegGroupGRPOTrainer expects multi_objective_aggregation='sum_then_normalize' (the default)")

    # Keep a copy of the rewards (gathered over all processes, one row per completion) for the step below.
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._last_rewards_per_func = rewards_per_func.detach().clone()
        return rewards_per_func

    @torch.no_grad()
    def _completion_confidence(self, out, rows):
        """Geometric-mean token probability of the selected completions under the current policy."""
        prompt_ids, prompt_mask = out["prompt_ids"][rows], out["prompt_mask"][rows]
        completion_ids, completion_mask = out["completion_ids"][rows], out["completion_mask"][rows]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logps, _, _ = self._get_per_token_logps_and_entropies(
            self.model, input_ids, attention_mask, completion_ids.size(1),
            batch_size=self.args.per_device_train_batch_size,
        )
        mask = completion_mask.to(logps.dtype)
        mean_logp = (logps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return mean_logp.exp().float()

    def _generate_and_score_completions(self, inputs):
        self._last_rewards_per_func = None
        out = super()._generate_and_score_completions(inputs)
        mode = "train" if self.model.training else "eval"
        if mode != "train" or self.neg_lam == 0.0:
            return out
        if self._last_rewards_per_func is None:
            raise RuntimeError("rewards were not captured: TRL internals changed, check _calculate_rewards")

        G = self.num_generations
        weights = self.reward_weights.to(self._last_rewards_per_func.device).unsqueeze(0)
        rewards = (self._last_rewards_per_func * weights).nansum(dim=1)           # (N_total,)
        if rewards.numel() % G != 0:
            raise RuntimeError(f"{rewards.numel()} rewards is not a multiple of num_generations={G}")

        grouped = rewards.view(-1, G)
        all_wrong = (grouped < self.correct_threshold).all(dim=1)                # (num_groups,)
        target = all_wrong.repeat_interleave(G)                                   # (N_total,)
        if self.neg_only_formatted:
            target = target & (rewards > 0)

        # keep this process's slice (same slicing TRL uses for the advantages)
        n_local = out["advantages"].size(0)
        start = self.accelerator.process_index * n_local
        local_target = target[start:start + n_local].to(out["advantages"].device)
        rows = local_target.nonzero(as_tuple=True)[0]

        frac_groups = all_wrong.float().mean().item()
        mean_conf = float("nan")
        if rows.numel() > 0:
            if self.conf_mode == "seq":
                conf = self._completion_confidence(out, rows).to(out["advantages"].dtype)
            else:
                conf = torch.ones(rows.numel(), dtype=out["advantages"].dtype, device=out["advantages"].device)
            adv = out["advantages"].clone()
            adv[rows] = adv[rows] - self.neg_lam * conf
            out["advantages"] = adv
            mean_conf = conf.mean().item()

        self._metrics[mode]["neggroup/frac_all_wrong_groups"].append(frac_groups)
        self._metrics[mode]["neggroup/penalised_completions"].append(float(rows.numel()))
        if rows.numel() > 0:
            self._metrics[mode]["neggroup/mean_conf"].append(mean_conf)
        return out
