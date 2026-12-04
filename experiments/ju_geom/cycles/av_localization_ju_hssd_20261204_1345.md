WIN: 0 | Q4 scratch 40-epoch twin term 사전등록 | src: outputs/hssd_research/scratch40_pairs.json
# Q4 · scratch 40 epoch에서의 twin term

Scratch, lr 1e-3, 40 epoch, seed 0·1에서 twin term과 같은 seed contrast-only control을 비교한다. Val lite-19 acoustic R@1m scene macro가 주지표다. 기존 짧은 scratch 결과를 덮지 않도록 별도 run 디렉터리를 쓴다.

- **Go** 조건은 두 seed 각각에서 twin − control ≥ +2.0 pt이며 paired scene bootstrap 95% CI 하한 > 0이다. Scratch 장기 학습 효과로 해석한다.
- **Kill** 조건은 그 외다. 미완료인 경우 판정 보류를 명시한다. 이 실험은 test를 승인하지 않는다.
- 실행은 `queue/jobs/04_scratch40.sh`. Fused를 대조군 best w에서 보조 보고한다.
