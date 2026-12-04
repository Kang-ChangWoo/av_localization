WIN: 0 | Q1 predicted-depth vision 판정기 사전등록 | src: outputs/hssd_research/vision_pred/pilot_gate.json
# Q1 · 19-scene predicted-depth fusion

GT-depth proxy가 실제 예측 오차를 제거하므로, 동일 피처·헤딩·fused 프로토콜에서 실제 UnLoc 예측으로 판정한다. 동결 동료 encoder 및 Cycle 13 seed 0 epoch 4의 contrast-only control과 twin term을 비교한다. 기존 GT-depth 결과를 비교 기준으로 둔다.

- **Go** 조건은 pilot val 3개 전체에서 sample ID를 맞춘 location과 scale의 최대 절대 오차가 각각 ≤ 0.001인 것이다. 통과하면 val 19개를 내보내고 고정 모델 3개를 vpred로 평가한다. R@1m scene macro와 control best w에서의 paired scene CI를 보고한다.
- **Stop** 조건은 모델 또는 원본을 재현할 수 없거나 위 기준을 어기는 것이다. 전체 추론과 fused 평가를 중단하고 pilot 결과를 보고한다.
- Go는 판정기 검증이다. Test는 사용하지 않는다. 실행은 `queue/jobs/01_vpred.sh`, 후속 결과는 `outputs/hssd_research/lite_fused_eval_vpred.json`.
