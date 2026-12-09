# EXPERIMENTS.md: append one row per finished experiment

| date | agent | run | one change vs A config | best val wrong (ckpt) | train wrong | verdict | insight |
|---|---|---|---|---|---|---|---|
| Dec 7 | human | baseline | starter prompt, qv_r8, G4, 64 tok | 17 (final) | - | baseline | 94.3% val |
| Dec 7 | human | s3_r1 | split3 prompt, mlp_r2_qv_r1, 300 steps | 4 (250) | - | +4.4 pts | prompt design is the big lever |
| Dec 7 | human | s3_nofilter | no pass-rate filter | 4 (200) | - | no diff | filtering irrelevant at round 1 |
| Dec 7 | human | s3_r2 | continue r1 on 39 live questions | 6 (50) | - | worse | no GRPO signal left in train |
| Dec 8 | human | sweep_A_attn7 | attn_r7, 400 steps | **2 (400)** | 10 | **best** | |
| Dec 8 | human | sweep_B_g16 | G=16 | 3 (400) | 7 | backup final | |
| Dec 8 | human | sweep_D | attn_r7 + G16, 600 steps | 3 (500) | 6 | public 0.967 | train acc overfits |
| Dec 8 | human | tier1 | fp32 inference / SVD soups | 3-4 | 7-12 | no gain | keep bf16, single ckpt |
| Dec 8 | human | t2_H_hardtail | continue A on a*b-c + greedy-wrong, G32 T1.2 | 4 (25) | 4 | worse | memorizes train tail |
| Dec 8 | human | t2_L_temp08 | rollout temperature 0.8 | 2 (350) | 11 | tie | |
| Dec 8 | human | t2_S_seed7 | seed 7 | 3 (350) | 9 | - | seed noise ~ +-2 val q |
| Dec 9 | human | t3_split3s_A | final subtraction split tens/ones | running | | | frozen 89% (a*b-c 38%) |
