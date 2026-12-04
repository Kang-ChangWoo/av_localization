WIN: 2 | 3 scene × 6 encoder seed 재현; test-time floorplan에 가구가 필요한 oracle | src: av_localization/experiments/ju_geom/results/furnished_bank_cycle19.json
# HSSD 오디오–비전 위치 추정 · 창우님께

융합 규칙 변경은 Kill이다. 테스트 성능의 큰 차이는 학습 scene을 늘렸을 때 나타났고, 같은 규모에서 자체 모델의 fused R@1m은 동료 모델보다 1.1 pt 낮았다. 그다음 남은 병목은 가구가 있는 관측 질의와 빈 floorplan bank 간의 불일치였다. Encoder와 특징 수정의 재현 가능한 이득은 약 +1 pt에 머물렀다. Cycle 19에서는 가구를 bank에 넣자 세 val scene에서 사전등록한 acoustic 기준을 통과했고 GT-depth fused macro가 +16.13 pt 올랐다. Go이며 WIN 2다. Cycle 13의 control·twin 두 arm에서 seed 0·1·2의 체크포인트 여섯 개가 각 scene에서 acoustic +10 pt 이상과 fused 양수를 재현했다. 각 scene에서 두 지표의 평균 Δ는 체크포인트 간 표본 SD를 넘었다.

| 비교 | 검증한 수치 | JSON 출처 |
|---|---|---|
| 융합 규칙 | 고정 융합 test R@1m **70.4%**. 최고 대안 gate **+0.27 pt** [−0.20, +0.75]. | `results/fusion_rules_colleague.json` |
| 학습 규모 | 12-scene frozen → 116-scene 자체 모델 test fused **63.1 → 69.4%**. 동료 **70.4%** 대비 **−1.1 pt** (paired scene bootstrap [−2.46, 0.00] pt, scene 3개). | `results/test_eval_from_emb_three_encoders.json`, `results/test_eval_from_emb_colleague_vs_mine.json`, `results/audit_20261205_0500.txt`. 학습 규모는 acoustic pilot `config.json`, `encoder_runs/scaled116_s0/history.json`. |
| 불일치 oracle | 동료 val-3 acoustic **51.6 → 78.6%**, twin gap **+27.0 pt**. Scratch 대조군 gap **23.4 pt**. | `results/twin_oracle_colleague.json`, `results/eval_colleague_ckpt_cycle16.json` |
| Encoder·특징 수정 | Twin loss **+1.04 pt** [+0.66, +1.43], 5 seed 평균. 특징 정합 **+2.00 pt** [−0.06, +4.11], CI가 0 포함. | `results/cycle13_seeds34_pairs.json`, `results/input_align_all116.json` |
| Cycle 18 · 가구 포함 bank | Acoustic **56.62 → 75.59%**, **+18.97 pt** [+15.00, +23.09]. 역방향 twin 대조 **−14.56 pt**. | `results/furnished_bank_cycle18.json` |

**반증한 가설**은 적응형 융합이나 현재의 encoder·특징 수정만으로 큰 가구 불일치 격차를 닫을 수 있다는 것이다. 가구가 없는 twin query를 furnished bank에 넣었을 때의 하락도 형상 일치의 역할을 뒷받침한다.

**남은 불확실성**은 추가 scene에서의 재현, 예측 depth와 test split으로의 전이, 그리고 가구와 native stage 차이의 개별 기여다.

**결정 요청**은 test-time floorplan의 입력 계약이다. 가구 형상을 확보할 수 있다면 Cycle 19 판정으로 furnished 입력의 투자 가치를 정한다. 빈 floorplan만 제공되는 조건을 유지한다면 가구 포함 oracle은 상한으로 두고 floorplan-only 성능과 개선 방향을 따로 판단한다.
