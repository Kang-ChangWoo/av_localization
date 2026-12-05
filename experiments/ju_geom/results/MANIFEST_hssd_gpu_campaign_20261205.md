# n1 HSSD GPU campaign artifacts

Scratch root on n1 is `/root/local1/changwoo/av_localization_ju/gpu_campaign_20261205`. Training and evaluation inputs are read from the existing HSSD workspace. The tables below describe output locations populated as the jobs finish.

| Artifact | Path relative to scratch root |
|---|---|
| Detached job logs, trainer PIDs and exit status | `outputs/hssd_research/logs/` |
| Cycle 26 seed 0–2 checkpoints and histories | `outputs/hssd_research/colleague_ft/furnished_pairs_s{0,1,2}/` |
| Cycle 26b seed 0–2 checkpoints and histories | `outputs/hssd_research/colleague_ft/combined_s{0,1,2}/` |
| Cycle 28 per-scene frame cache, model checkpoints and per-seed validation predictions | `outputs/hssd_research/descriptor_cycle28/` |
| Paired hit arrays and per-seed evaluation receipts | `outputs/hssd_research/campaign_metrics/` |
