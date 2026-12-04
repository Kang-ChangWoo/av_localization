# HSSD audio–vision floorplan localization

Can acoustics improve localization from vision and a floorplan, and how much of the acoustic error comes from matching a furnished query to an empty floorplan bank? The primary localization metric is R@1m. The full pilot uses 36 yaw hypotheses in three scenes per evaluation split. Lite uses six headings over 19 validation scenes. Lite fusion currently uses a GT-depth proxy.

## Current results

| Evidence | R@1m or decision | Source |
|---|---|---|
| Pilot test, val-selected fixed fusion | 12-scene frozen **63.1%**, 116-scene own encoder **69.4%**, colleague **70.4%**. Own vs colleague **−1.09 pt**, scene bootstrap **[−2.46, 0.00] pt** over three reused test scenes. | [Encoder scores](results/test_eval_from_emb_three_encoders.json), [CI recheck](results/audit_20261205_0500.txt) |
| Training-free fusion | Best alternative **+0.27 pt** on the existing test split vs the colleague fixed-weight baseline. Below the registered +4.5 pt bar. | [Fusion rules](results/fusion_rules_colleague.json) |
| Val-3 acoustic mismatch oracle | Observed query **51.6%**, floorplan twin **78.6%**, gap **+27.0 pt**. | [Twin oracle](results/twin_oracle_colleague.json) |
| Paired twin-loss training, lite val-19 | Acoustic **+1.04 pt** over the matched control across five seeds. Scene CI **[+0.66, +1.43] pt**. Below the original +4.5 pt bar. | [Five-seed comparison](results/cycle13_seeds34_pairs.json) |
| Furnished-bank oracle, val-3 | Frozen colleague acoustic **+18.97 to +36.25 pt** per scene. GT-depth fused macro **54.07% → 70.20%**, **+16.13 pt** at the floorplan-selected weight. Reverse twin control negative in every scene. All six fine-tuned checkpoints passed the acoustic and fused gates in all three scenes. **Go / WIN 2**. | [Cycle 19 result](results/furnished_bank_cycle19.json), [Cycle report](cycles/av_localization_ju_hssd_20261204_1700.md) |
| Predicted depth | Pilot equivalence gate **Stop**. Max location/scale errors **0.501953 / 0.304684** exceeded tolerance **0.001**. | [Pilot gate](results/unloc_vpred_pilot_gate.json) |

The furnished-bank comparison uses native furnished geometry on validation. The existing structural bank also differs in its stage construction. Predicted-depth transfer and test-scene generalization remain open. The [audit](cycles/av_localization_ju_hssd_20261205_0500.md) describes historical test reuse and the CI correction.

## Layout and runtime

- [src](src) is the runnable Git snapshot. The live project uses `hssd_research/`.
- [archive](archive) contains earlier HSSD fusion variants and Replica/MP3D pilots.
- [cycles](cycles) contains preregistrations, outcomes and the audit.
- [results/INDEX.md](results/INDEX.md) maps result summaries to cycles and their raw paths.
- [tests](tests) contains plain Python assertion checks.

Run from the live HSSD workspace. Set `HSSD_WORKSPACE` to the same directory when using an external checkout. The workspace supplies `code/acoustic_branch` and the read-only `workspace/hssd_root`. Use a fresh tag or suffix for new runs.

```bash
cd /root/storage/implementation/shared_audio/av_localization_ju
P=/opt/conda/envs/shared_audio/bin/python
J="$PWD/av_localization/experiments/ju_geom"
S="$J/src"
A="$J/archive/hssd"
O="$PWD/outputs/hssd_research"
export PYTHONDONTWRITEBYTECODE=1
"$P" -B "$J/tests/test_audit.py"
"$P" -B "$J/tests/test_stage2.py"
```

Raw outputs live under `/root/storage/implementation/shared_audio/av_localization_ju/outputs/hssd_research/`. Key subdirectories are `lite_val/` for caches, `lite_fused_perscene/` for per-query hit grids, `emb*/` for embeddings, `encoder_runs/` and `colleague_ft/` for checkpoints, and `furnished_bank/<scene>/` for schedules, RIRs, features and render receipts.

## Validation and training

The following templates use the variables above. Most evaluators are CPU-only. Use an allocated device for CUDA training and retain the original outputs by choosing unique run names.

| Purpose | Command |
|---|---|
| Build lite acoustic and vision caches | `"$P" "$S/lite_val_bank.py"`, then `"$P" "$S/lite_val_envelope.py"` and `"$P" "$S/lite_vision_gt.py"` |
| Acoustic-only lite-19 | `"$P" "$S/lite_eval.py" --encoders "scaled=$O/encoder_runs/scaled116_s0/best_ep5.pt" --tag _my_val` |
| Frozen colleague baseline on lite-19 and pilot val-3 | `"$P" "$S/colleague_encoder_eval.py"` |
| Colleague-format checkpoint on full val-3 and lite-19 | `"$P" "$S/eval_colleague_ckpt.py" --ckpts colleague=colleague "twin=$O/colleague_ft/twin_s0/ep4.pt" --tag _my_val`. Use `--no-lite` for only val-3. |
| Fused lite-19 and per-scene hit grids | `"$P" "$S/lite_fused_eval.py" --ckpts colleague=colleague "twin=$O/colleague_ft/twin_s0/ep4.pt" --tag _my_val`. Add `--check` for the 3-scene alignment check or `--bank-dir "$O/furnished_bank"` for the available furnished val banks. Pass `:bank` after a two-tower checkpoint. |
| Paired lite comparison | `"$P" "$S/pairwise_lite.py" "$O/lite_fused_perscene/twin_my_val.npz" "$O/lite_fused_perscene/colleague_my_val.npz"`. For multi-seed analysis use the ordered pairs and `--protocol` in `src/queue/jobs/02_cycle13_seeds34.sh` or `04_scratch40.sh`. |
| Predicted-depth pilot and score maps | `/opt/conda/envs/unloc/bin/python -B "$S/unloc_depth_infer.py" --pilot-only`. After a passing export, `"$P" "$S/lite_vision_gt.py" --pred-dir "$O/vision_pred/val"` and `"$P" "$S/lite_fused_eval.py" --vision vpred --tag _my_val`. |
| 12-scene in-scene training | `"$P" "$S/train_encoder_inscene.py" --arm inscene --seed 91`. Use `--arm 8way` for the matched control. |
| 116-scene in-scene training | `"$P" "$S/train_encoder_scaled.py" --tag scaled116_recheck --seed 91 --device cuda`. Prepare missing train shards with `"$P" "$S/extract_dense_bank.py" --split train --all-split-scenes`. |
| Paired features and twin fine-tuning | `"$P" "$S/twin_pair_feats.py"` for pilot train/val and `"$P" "$S/twin_pair_feats.py" --all` for 116 train scenes. Run `"$P" "$S/finetune_twin_align.py" --arm twin --seed 91 --device cuda --run-suffix _recheck` and repeat with `--arm control`. |
| Input alignment | `"$P" "$S/input_align.py" --train-split train_all --tag _my_val` uses the train twin feature cache and colleague val bank embeddings. |
| Colleague bank caches | `"$P" "$S/colleague_bank_dump.py" val` and `"$P" "$S/colleague_bank_feats.py" val`. |
| Twin and feature oracles | Run `oracle_twin.py`, `oracle_twin_train.py`, `twin_oracle_colleague.py` or `twin_feature_hybrid.py` with `"$P" "$S/script.py"`. Frozen-pair input comes from `twin_pairs.py` and `dump_embeddings.py`. |
| Projected and vision-conditioned twin | `"$P" "$S/invariance_projection.py"` or `"$P" "$S/vision_conditioned_twin.py"`. Default evaluation uses validation. |
| Furnished oracle | `"$P" "$S/render_furnished_bank.py" --dry-run --scene 108736737_177263406` checks the render inputs and CPU runtime. After rendering, `"$P" "$S/furnished_bank_eval.py"` evaluates Cycle 18. For the fixed Cycle 19 inputs use `"$P" "$S/furnished_bank_cycle19.py" --check-inputs`; the historical render sequence is `src/run_furnished_bank_cycle19.sh`. |

Use the original `queue/` launcher only for scheduled live jobs. The copy under `src/queue/` records the commands and dependencies.

## Historical evaluators and held-out test

A new test run requires the cycle's documented Go, frozen checkpoints and validation-selected weights. The three pilot test scenes have already been reused in historical reports. A new generalization claim needs fresh holdout scenes.

- Embedding-based test template: `"$P" "$S/test_eval_from_emb.py" --evaluate-test --encoders "colleague=colleague:$val_w_colleague" "candidate=$emb_tag:$val_w_candidate" --tag _approved_cycle`. Prepare candidate embeddings with `colleague_test_bank.py --evaluate-test --ckpt "$candidate" --tag "$emb_tag"` or `dump_embeddings_encoder.py --encoder "$candidate" --tag "$emb_tag" --splits test`, depending on checkpoint format.
- Full re-encoding template: `"$P" "$S/test_eval_encoder.py" --evaluate-test --encoders "reference=$reference" "candidate=$candidate" --tag _approved_cycle`. It selects weights on pilot val and evaluates the fixed selections on test.
- Historical fusion rules: `"$P" "$S/fusion_rules.py" --evaluate-test --tag colleague --result-suffix _approved_cycle`.
- Archived HSSD stages: `PYTHONPATH="$S" "$P" "$A/stage1_fusion.py" --help`; likewise for `stage2_features.py`, `stage2_train.py`, `stage3_adapt.py` and `stage4_bidir.py`. Build Stage 2 feature caches with the same `--w0`, `--M` and control settings used by its trainer. Stages 3–4 use embeddings from `dump_embeddings.py`, rays from `recover_rays.py` and `true_rays.py`, and Stage 4 also uses `dump_obsfeat.py`.
