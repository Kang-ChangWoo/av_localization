WIN: 0 | Q2 twin term seed 3·4 재현 사전등록 | src: outputs/hssd_research/cycle13_seeds34_pairs.json
# Q2 · Cycle 13 twin term 5-seed 재현

동료의 116-scene encoder 초기값에서 동일 배치와 6 epoch를 사용해 seed 3·4의 twin term과 contrast-only control을 짝지어 학습한다. 기존 seed 0 ep4 및 seed 1·2 ep6과 함께 val lite-19에서 Δacoustic R@1m을 집계한다. 같은 scene의 seed 평균을 낸 후 scene bootstrap 95% CI를 구한다.

- **Go** 조건은 5-seed 평균 Δacoustic > seed 간 표본 표준편차 및 scene CI 하한 > 0이다. 부가 항의 재현으로 기록한다.
- **Stop** 조건은 그 외다. 원래 +4.5 pt 바는 그대로다. 재현만으로 WIN 2나 test를 승인하지 않는다.
- 실행은 `queue/jobs/02_cycle13_seeds34.sh`. Fused를 대조군 best w에서 보조 보고한다.
