WIN: 1 | twin 정합 항: 3 seed 모두 대조군 대비 acoustic +0.8~1.0(scene CI 0 배제)이나 사전등록 바(+4.5) 미달 | src: av_localization/experiments/ju_geom/results/lite_fused_eval_cycle13.json
# av_localization_ju / HSSD — 사이클 13: twin 정합 손실로 encoder 미세조정 (2026-12-04 08:45 서버 시각, 사전등록)

## 병목 → 오라클 → 지금까지
사이클 10~12: 동료 116 scene encoder의 acoustic 오류 중 27 pt는 가구 불일치(twin 오라클), 초기 에너지+엔벨로프에 국소화, 동결 encoder 앞의 사후 입력 사상은 최대 +2.0(116 scene, 3/3 scene 양수, twin 무해, 용량-반응 있음)으로 기준 미달 Kill. 남은 길 = **encoder 자체를 쌍으로 재학습**.

## 가설
동료 encoder를 116 scene의 (가구 질의, 평면도 twin) 61,461쌍으로 미세조정할 때, **자기 twin과의 임베딩 코사인을 직접 당기는 항**(twin 정합)을 넣으면 넣지 않은 대조군보다 가구 질의의 acoustic R@1m이 오른다.

## 설계 (CPU, 쌍 특징 캐시 사용)
- 같은 초기값(동료 best.pt), 같은 seed·배치·lr(1e-4)·τ(0.1)·4 epoch. **유일한 차이 = 정합 항 λ(1−cos(q_i, twin_i)), λ=1.**
- 대조군(control): scene 내 softmax 대조 손실(질의 → 배치의 twin들; 0.5 m·15° 안은 양성 집합).
- 음성 대조: 대조군 자체가 동결(51.6)보다 크게 떨어지면 "미세조정이 해롭다"는 혼동 요인 → 그 경우 두 arm의 차이만 해석.
- 학습 검증: epoch별 con 손실, 코사인 gap(1−cos), param drift 기록.
- 평가: (1) val 3 scene 전체 프로토콜(36 heading, 6 물리 base; 특징 캐시 `emb_colleague_feats/val`), (2) **19 val scene lite**(엔벨로프 추가 캐시 `lite_val/*_env.npz`), scene-cluster CI. test는 Go일 때만 1회.

## 사전등록 판정 (twin arm − control arm, 같은 epoch 중 val-3 best)
- val-3 acoustic **≥ +4.5** 이고 **lite-19 Δ의 scene-cluster CI가 0을 배제** → Go: test 1회(fused w는 val 선택), seed 1개 추가.
- val-3 0~+4.5 또는 lite-19 CI가 0 포함 → Unknown: λ·epoch 탐색 없이, seed 1개만 추가해 재판정.
- ≤ 0 → Kill: "가구 불변성은 twin 쌍으로 직접 학습해도 안 생긴다" → 가구 불일치 극복은 데이터(가구 포함 평면도 렌더) 쪽 문제로 결론.

## 결과 (2026-12-04 10:00 서버 시각) — 사전등록 기준 **미달(Unknown 구간)**: 정합 항은 작지만 세 seed에서 일관된 +1 pt
학습 검증: 두 arm 모두 con 손실 1.49→1.33(4 ep)/1.27(6 ep), drift 3.8~5.1; twin arm만 자기-twin 코사인 gap 0.243→0.215로 감소(의도대로). 평가는 (A) val-3 full 프로토콜, (B) 19 scene lite acoustic, (C) 19 scene lite **fused**(GT-ray vision proxy, 6 heading; 사이클 14 판정기, 절대값은 낙관적·상대 비교용).

### (B)(C) 19 scene lite — Δ는 동료 encoder 대비, [ ]는 scene-cluster 95% CI
| arm | acoustic macro | Δac | fused macro (w) | Δfused @ 동료 w | 개선 scene |
|---|---|---|---|---|---|
| 동료 encoder (기준) | 38.6 | — | 50.9 (.45) | — | — |
| control s0 ep4 | 41.8 | +3.2 [+2.1, +4.2] | 52.0 (.50) | +1.1 [+0.2, +1.9] | 13/19 |
| **twin s0 ep4** | **42.8** | **+4.2 [+3.3, +5.1]** | 52.7 (.55) | +1.6 [+0.9, +2.4] | 15/19 |
| control s1 ep6 | 41.5 | +2.9 [+2.0, +3.7] | 51.6 (.35) | +0.6 [−0.3, +1.5] | 12/19 |
| twin s1 ep6 | 42.3 | +3.7 [+2.9, +4.5] | 52.1 (.50) | +1.1 [+0.2, +2.0] | 14/19 |
| control s2 ep6 | 42.0 | +3.4 [+2.5, +4.4] | 52.5 (.50) | +1.5 [+0.6, +2.3] | 15/19 |
| **twin s2 ep6** | **43.0** | **+4.4 [+3.6, +5.2]** | **53.1 (.55)** | **+1.7 [+1.0, +2.4]** | 16/19 |
| scratch-init control ep12 (lr 1e-3) | 38.0 | −0.5 [−1.8, +0.7] | 50.1 (.45) | −0.9 [−1.9, +0.3] | 5/19 |
- **twin − control(같은 seed)**: acoustic +1.0 / +0.8 / +1.0, fused +0.7 / +0.5 / +0.6 — 세 seed 모두 양수. 쌍 CI는 per-scene 재실행 후 기재(진행 중).

### (A) val-3 full 프로토콜 (ep2; 나머지 epoch 진행 중)
| arm | acoustic | 5 m 초과 | fused (w) | Δac vs 동료 [query CI] |
|---|---|---|---|---|
| 동료 | 51.6 | 25.8 | 81.2 (.15) | — |
| control s0 ep2 | 52.9 | 26.2 | 81.0 (.10) | +1.3 [−0.7, +3.3] |
| twin s0 ep2 | 53.5 | 24.8 | 81.5 (.15) | +1.9 [−0.1, +4.0] |
- twin − control(val-3) = **+0.6** → 사전등록 Go 기준(+4.5) 미달. seed 3개를 이미 추가했으므로 규칙상 재판정: **정합 항의 효과는 실재하지만(3/3 seed, 19 scene) 크기가 +1 pt 수준**. 27 pt 가구 gap을 "직접 당기는 손실"로는 거의 못 줄인다 → 주 기여로는 **Kill**, 부가 항으로는 공짜 +1.

### 부수 발견 (사전등록 밖, 별도 보고)
1. **동료 encoder를 61k 쌍으로 4~6 epoch(GPU 8초/epoch) 더 미세조정하는 것만으로 lite acoustic +3, fused +1(CI 0 배제).** 사이클 7(내 12→116 scene fine-tune, lite +1.9 vs 동료)과 같은 크기 → "쌍 데이터 위에서 더 돌리면 조금 더 나온다"는 재현.
2. **무작위 초기화에서 12 epoch(약 2분 GPU)만 돌려도 동료 encoder 수준(38.0 vs 38.6)에 도달.** 동료 파이프라인의 추가 설계(mined negatives, 긴 학습)가 이 데이터에서 더 주는 것이 없다 → 병목은 모델·학습이 아니라 **데이터(가구 불일치)**임을 한 번 더 확인.

### 쌍 비교 확정치 (per-scene 재실행, scene-cluster 95% CI; 2026-12-04 10:50 서버 시각)
| 비교 | acoustic Δ | 개선 scene | fused Δ (control의 best w) | 개선 scene |
|---|---|---|---|---|
| twin − control, seed 0 (ep4) | **+0.98 [+0.44, +1.52]** | 14/19 | +0.66 [+0.32, +1.01] | 15/19 |
| twin − control, seed 1 (ep6) | **+0.82 [+0.40, +1.29]** | 15/19 | +0.27 [−0.09, +0.63] | 11/19 |
| twin − control, seed 2 (ep6) | **+0.99 [+0.57, +1.39]** | 15/19 | +0.38 [+0.08, +0.70] | 12/19 |
| control s0 − 동료 | +3.23 [+2.13, +4.23] | 16/19 | +1.07 [+0.20, +1.92] | 13/19 |
| val-3 full, twin − control (ep4): seed 0 +0.9, seed 1 +2.0; fused +0.3 / +0.4 | | | | |

### 최종 판정
- **사전등록 기준 미달 → 주 기여로는 Kill.** 정합 항은 세 seed·19 scene에서 **일관되게 +0.8~1.0 pt**(CI 0 배제)이고 fused로는 +0.3~0.7. 실재하지만 27 pt gap의 1/30이다.
- **"쌍 데이터로 더 미세조정"(control) 자체가 +3.2 acoustic / +1.1 fused**로 더 크고, 이것은 사이클 7의 결론(데이터 위에서 더 돌리면 조금 더 나온다)의 재현이다.
- 가구 불일치는 공유 encoder에 정합 손실을 더하는 방식으로는 넘지 못한다. 다음(사이클 15): **비대칭 두 타워**(질의 encoder만 적응). 그것도 작으면 encoder 쪽 연구는 종료하고 데이터(가구 포함 렌더) 쪽 결론을 창우에게 넘긴다.
