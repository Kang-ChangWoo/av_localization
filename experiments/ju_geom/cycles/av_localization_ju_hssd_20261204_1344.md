WIN: 1 | Q3 4-seed lite acoustic 40.4–41.2% (mean 40.75, SD 0.40) vs 동료 38.6 — seed-robust slight edge on acoustic-only; test fused parity → 등급 1 | src: av_localization/experiments/ju_geom/results/lite_eval_seeds23.json
# Q3 · 12→116-scene encoder parity

Cycle 7의 자체 116-scene 학습 레시피를 seed 2·3, 6 epoch로 실행하고 val-3 acoustic R@1m으로 best epoch를 선택한다. 기존 seed 0 ep5 및 seed 1 best와 함께 val lite-19 acoustic R@1m scene macro 평균·표본 SD·범위를 기록한다. 기준은 동료의 38.6%다.

- **Go** 조건은 4-seed 평균 ≥ 38.6%다. 해당 조건은 평균 parity 판정으로 기록한다.
- **Pivot** 조건은 평균은 기준 미만이고 한 seed 이상이 기준에 도달하는 경우다. Seed 의존성을 기록한다.
- **Stop** 조건은 모든 seed가 기준 미만이거나 4-seed 비교를 완성하지 못하는 경우다. Test는 사용하지 않는다.
- 실행은 `queue/jobs/03_scaled116_seeds23.sh`.

## 관측 결과

| Seed | Val-3 selected epoch | Lite-19 acoustic macro % | vs 38.6 pt |
|---|---:|---:|---:|
| 0 | 5 | 40.45 | +1.85 |
| 1 | 4 | 41.19 | +2.59 |
| 2 | 5 | 40.98 | +2.38 |
| 3 | 3 | 40.39 | +1.79 |

- 배운 점은 4개 seed 평균 **40.75%**, 표본 SD **0.40 pt**, 범위 **40.39–41.19%**라는 점이다. 동료 기준 38.6% 대비 평균 **+2.15 pt**다.
- 반증한 것은 이 고정 lite acoustic protocol에서 자체 encoder의 평균 parity가 한 seed에 의존한다는 해석이다.
- 남은 불확실성은 fused 및 test 성능이다. 이번 판정은 val acoustic 한정이다.
- 투자 판정은 사전등록한 평균 parity 확인이다. 이번 사전등록은 보조 지표인 lite-19 acoustic의 seed-spread/parity를 확인해 주지표 개선 기준 ②를 충족하지 않았고, 기존 test fused R@1m은 동료 대비 −1.1 pt [−3.0, +0.8]로 동등했으며(`results/test_eval_from_emb_colleague_vs_mine.json`), Cycle 7의 같은 acoustic 경향도 WIN 1로 기록했다.
