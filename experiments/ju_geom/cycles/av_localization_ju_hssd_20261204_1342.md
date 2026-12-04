WIN: 0 | Q1 UnLoc pilot 재현 실패, full-19 실행 중단 | src: av_localization/experiments/ju_geom/results/unloc_vpred_pilot_gate.json
# Q1 · 19-scene predicted-depth fusion

GT-depth proxy가 실제 예측 오차를 제거하므로, 동일 피처·헤딩·fused 프로토콜에서 실제 UnLoc 예측으로 판정한다. 동결 동료 encoder 및 Cycle 13 seed 0 epoch 4의 contrast-only control과 twin term을 비교한다. 기존 GT-depth 결과를 비교 기준으로 둔다.

- **Go** 조건은 pilot val 3개 전체에서 sample ID를 맞춘 location과 scale의 최대 절대 오차가 각각 ≤ 0.001인 것이다. 통과하면 val 19개를 내보내고 고정 모델 3개를 vpred로 평가한다. R@1m scene macro와 control best w에서의 paired scene CI를 보고한다.
- **Stop** 조건은 모델 또는 원본을 재현할 수 없거나 위 기준을 어기는 것이다. 전체 추론과 fused 평가를 중단하고 pilot 결과를 보고한다.
- Go는 판정기 검증이다. Test는 사용하지 않는다. 실행은 `queue/jobs/01_vpred.sh`, 후속 결과는 `outputs/hssd_research/lite_fused_eval_vpred.json`.

## 관측 결과 (2026-12-04 23:04 KST) · Stop

세 pilot에서 동일 sample ID 및 일치하는 epoch020 체크포인트로 fp16 추론했다. 사전등록 허용 오차는 각각 0.001이다.

| val scene | location 최대 절대 오차 | scale 최대 절대 오차 |
|---|---:|---:|
| 102344457 | 0.187500 | 0.262236 |
| 105515448_173104512 | 0.501953 | 0.254969 |
| 108736737_177263406 | 0.382812 | 0.304684 |

- 학습한 점은 이 호스트의 UnLoc 실행 경로가 기존 pilot과 수치적으로 일치하지 않는다는 점이다.
- 반증한 것은 현재 프레임 어댑터와 런타임 조합이 기존 pilot을 재현한다는 가설이다.
- 남은 불확실성은 원본 HSSD 어댑터와 실행 환경 중 어떤 차이가 오차를 냈는지다.
- 투자는 원본 추론 계약을 확보할 때까지 보류한다. Full-19 예측과 fused 평가는 중단했다.
