WIN: 0 | Q3 자체 116-scene encoder 4-seed parity 사전등록 | src: outputs/hssd_research/lite_eval_seeds23.json
# Q3 · 12→116-scene encoder parity

Cycle 7의 자체 116-scene 학습 레시피를 seed 2·3, 6 epoch로 실행하고 val-3 acoustic R@1m으로 best epoch를 선택한다. 기존 seed 0 ep5 및 seed 1 best와 함께 val lite-19 acoustic R@1m scene macro 평균·표본 SD·범위를 기록한다. 기준은 동료의 38.6%다.

- **Go** 조건은 4-seed 평균 ≥ 38.6%다. 해당 조건은 평균 parity 판정으로 기록한다.
- **Pivot** 조건은 평균은 기준 미만이고 한 seed 이상이 기준에 도달하는 경우다. Seed 의존성을 기록한다.
- **Stop** 조건은 모든 seed가 기준 미만이거나 4-seed 비교를 완성하지 못하는 경우다. Test는 사용하지 않는다.
- 실행은 `queue/jobs/03_scaled116_seeds23.sh`.
