WIN: 0 | Q4 scratch 40 epoch, Kill | src: av_localization/experiments/ju_geom/results/scratch40_pairs.json
# Q4 · scratch 40 epoch에서의 twin term

Scratch, lr 1e-3, 40 epoch, seed 0·1에서 twin term과 같은 seed contrast-only control을 비교한다. Val lite-19 acoustic R@1m scene macro가 주지표다. 기존 짧은 scratch 결과를 덮지 않도록 별도 run 디렉터리를 쓴다.

- **Go** 조건은 두 seed 각각에서 twin − control ≥ +2.0 pt이며 paired scene bootstrap 95% CI 하한 > 0이다. Scratch 장기 학습 효과로 해석한다.
- **Kill** 조건은 그 외다. 미완료인 경우 판정 보류를 명시한다. 이 실험은 test를 승인하지 않는다.
- 실행은 `queue/jobs/04_scratch40.sh`. Fused를 대조군 best w에서 보조 보고한다.

## 관측 결과

| Seed | Control acoustic % | Twin acoustic % | Δ pt | 95% scene CI pt | Δ fused pt at control best w |
|---|---:|---:|---:|---:|---:|
| s0 | 35.91 | 36.94 | +1.03 | [-0.40, +2.35] | +0.27 [-0.55, +1.14] |
| s1 | 37.14 | 37.15 | +0.02 | [-2.08, +1.95] | -0.30 [-1.53, +0.85] |

- 배운 점은 scratch 40 epoch의 두 seed Δacoustic 평균이 **+0.53 pt**라는 점이다.
- 반증 여부는 각 seed의 +2.0 pt와 CI 조건으로 판단했다. 사전등록 판정은 **Kill**이다.
- 남은 불확실성은 다른 초기값과 데이터에서의 효과다.
- 투자 판정은 **Kill**이다. 이 실험의 두 seed는 WIN 2의 seed 조건과 test 실행 조건을 충족하지 않는다.
