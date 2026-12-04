WIN: 1 | 파일럿 v1 재현(test fused 63.1 정확 재현) 및 고정 w 기준선 확립; 이후 사이클에서 동료 encoder로 70.4가 진짜 기준선임이 확인됨 | src: av_localization/experiments/ju_geom/results/test_eval_from_emb_three_encoders.json
# HSSD adaptive fusion / bidirectional adapter study — 2026-10-21

Data: HSSD ReliabilityFusion pilot v1 (train 6 / val 3 / test 3 scenes; test 1472 queries). Frozen UnLoc vision
(11 rays + confidence; test rays recovered from the cached score map, median error 2–4 cm) and frozen acoustic encoder
(128-d query/candidate embeddings on a 0.2 m × 36-yaw bank). Metric: R@1m on test, mean ± sd over 3 seeds; Δ and 95 %
paired-bootstrap CI against the val-selected fixed weight w = 0.10 (63.1), or against the same rule recomputed on
recovered rays (61.8) whenever a variant touches the vision rays. Every learned part is zero-initialised so epoch 0 is
exactly the fixed rule; the epoch is chosen on val scene-macro R@1m. "learning check" = selected epoch range, loss start→end,
parameter drift from init (where logged), train R@1m. Full machine table: `ABLATION_TABLE.md`.

## A. Fixed rules (no training)

| rule | R@1m | Δ vs 1:1 [CI] |
|---|---|---|
| vision only | 45.9 | −5.7 [−8.6, −2.8] |
| acoustic only | 24.5 | −27.2 |
| 1:1 (pilot v1) | 51.6 | — |
| top-K rerank | 51.4 | −0.2 |
| fixed w = 0.10 (val) | **63.1** | **+11.5 [+9.0, +14.0]** |
| probability mixture (val) | 60.2 | +8.6 |

## B. Adaptive weights (frozen scores, gate learned)

| variant | input to the gate | R@1m | Δ [CI] | verdict |
|---|---|---|---|---|
| query gate | score margins / sharpness | 62.8 ± 0.3 | −0.3 [−1.0, +0.4] | no gain |
| candidate gate | per-pose z_v, z_a, context | 62.7 ± 0.4 | −0.4 [−1.0, +0.2] | no gain |
| region gate | candidate floorplan geometry | 62.8 ± 0.2 | −0.3 [−0.4, 0.0] | no gain |
| rich query gate | + acoustic embedding + furniture residuals | 62.9 ± 0.2 | −0.2 [−0.9, +0.5] | no gain |

Diagnosis: a per-query oracle weight would reach 78.7 (+15.6), but whether a query needs more or less audio is not
predictable from GT-free features (63 % vs 58 % majority; the acoustic embedding gives 50 %). Gates fail for lack of
signal, not for lack of headroom.

## C. Modality-friendly adapters (encoders frozen)

| variant | objective | R@1m | Δ [CI] | vision-only | verdict |
|---|---|---|---|---|---|
| audio low-rank adapter | fusion | 62.6 ± 0.4 | −0.5 [−1.4, +0.3] | | no gain |
| audio low-rank adapter | audio only | 62.9 ± 0.6 | −0.2 | | no gain |
| vision ray reweighting | fusion | 63.1 ± 0.3 / 64.0 ± 0.5 (rec. rays) | +1.3 [0.0, +2.6] / +2.2 [+0.8, +3.6] | | small gain |
| vision ray reweighting | vision only | 63.1 ± 0.4 / 63.6 ± 0.2 | +1.3 / +1.7 | | same as fusion objective |
| both adapters | fusion | 63.4 ± 0.1 | +1.6 [+0.1, +3.1] | | = vision adapter |
| both + query / candidate gate | fusion | 63.3 / 63.5 | +1.4 / +1.7 | | gate adds nothing |

## D. Cross-modal conditioning

| variant | R@1m | Δ [CI] | vision-only | verdict |
|---|---|---|---|---|
| A→V: audio-conditioned ray weights+offsets | 63.5 ± 0.4 | +1.7 [−0.2, +3.5] | 45.3 | gain… |
| A→V, audio replaced by zeros (param-matched) | 63.4 ± 0.2 | +1.6 | 45.6 | …not from audio |
| A→V, audio shuffled | 62.8 ± 0.5 | +1.0 | 44.6 | |
| A→V, vision-only objective | 63.8 ± 0.8 | +1.9 [+0.2, +3.8] | **47.0** | vision branch +2.2… |
| same without audio | 62.9 ± 0.5 | +1.1 | **47.1** | …also not from audio |
| V→A: reflection-time FiLM, probabilistic prior | 62.8 ± 0.1 | −0.3 | | no gain (learned, drift 1.3) |
| V→A: deterministic prior / prior zeros / shuffled / audio-only objective | 62.7–63.3 | −0.4 … +0.2 | | no gain |
| V→A: embedding-level o' = o + f(o, rays) | 63.1 ± 0.0 | 0.0 (init selected) | | no gain |
| V→A embedding: zeros / shuffled / audio-only objective | 62.8–63.4 | −0.3 … +0.3 | | no gain |
| V→A symmetric (query rays + candidate floorplan rays) | 64.0 ± 0.7 | +0.9 [−0.7, +2.6] | | not significant |
| symmetric, audio-only objective | 63.0 ± 0.5 | −0.1 | | no gain |
| visible-region synthetic RIR (image-source, 7 variants) | 63.0–63.4 | −0.1 … +0.3 | | no gain, mostly init selected |

## E. Intertwined bidirectional (A→V rays feed V→A; joint fusion objective)

| variant | R@1m | Δ [CI] | train R@1m | verdict |
|---|---|---|---|---|
| embedding V→A + A→V | 63.8 ± 0.9 | +2.0 [+0.2, +3.8] | 74.9 | = A→V alone |
| same, both inputs zeros | 63.2 ± 1.0 | +1.4 | 80.3 | capacity, not cross-modal info |
| symmetric V→A + A→V | 63.7 ± 0.3 | +1.9 [−0.1, +3.8] | 78.7 | = A→V alone |
| symmetric + candidate gate | 63.3 ± 1.3 | +1.5 | 79.9 | gate adds variance |
| reflection-time V→A + A→V (fixed / cand / query / region gate) | 62.5–63.0 | +0.7 … +1.2 | | worse than A→V alone |
| rich query gate + A→V | 63.8 ± 0.4 | +2.0 [+0.2, +3.8] | 75.3 | = A→V alone |

## F. Interpretation

1. Changing only the fusion ratio from 1:1 to 0.10 is worth +11.5; no learned gate (four kinds, incl. one fed the
   acoustic embedding and furniture residuals) beats that fixed ratio, although an oracle ratio would add +15.6.
2. The only reproducible learned gain is re-learning the 11 vision-ray weights/offsets: +1.3 … +2.2, CI mostly
   excluding 0, and the vision branch itself rises 44.8 → 47.0 under a vision-only objective. Audio conditioning,
   the fusion objective, and cross-modal propagation add nothing beyond that (zeros / shuffled controls equal).
3. Nothing that modifies the acoustic side on top of the frozen encoder helped: low-rank adapter, time-aligned
   reflection prior, embedding-level geometry conditioning, symmetric candidate conditioning, synthetic visible RIR.
   Train R@1m climbs to 70–80 while val/test stay flat: with 6 train scenes the audio adapters memorise rooms.
4. Failure structure at w = 0.10 (543 misses): 213 have the truth outside the vision top-10 modes (86 of them inside
   the acoustic top-5); 330 have it inside but both modalities rank it ~3rd–4th. Ratio tuning cannot fix the second
   group; candidate-level evidence must improve. Marginalising acoustic yaw (−1.5) and restricting to mode centres
   (−4 … −5) both hurt.
5. Bug found and fixed: FiLM with gamma and gain both zero-initialised had zero gradient and sat at init for 15 epochs;
   those runs were discarded and rerun. Parameter drift is now logged per epoch and reported per row.
6. Recovered test rays do not bias conclusions: the recovered-ray rerun of the vision adapters matches the
   true-ray numbers within seed noise.

Next lever (not done): the acoustic encoder itself (furnished vs proxy query: acoustic-only 57.9 → 28.9 on val) or
more training scenes; on the fusion side, candidate-level evidence that ranks the truth above the 3rd–4th place.
