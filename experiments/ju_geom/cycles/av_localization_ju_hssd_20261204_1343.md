WIN: 1 | Q2 twin term 5-seed +1.04 pt, 부가 항 Go (auxiliary only) | src: av_localization/experiments/ju_geom/results/cycle13_seeds34_pairs.json
# Q2 · Cycle 13 twin term 5-seed 재현

동료의 116-scene encoder 초기값에서 동일 배치와 6 epoch를 사용해 seed 3·4의 twin term과 contrast-only control을 짝지어 학습한다. 기존 seed 0 ep4 및 seed 1·2 ep6과 함께 val lite-19에서 Δacoustic R@1m을 집계한다. 같은 scene의 seed 평균을 낸 후 scene bootstrap 95% CI를 구한다.

- **Go** 조건은 5-seed 평균 Δacoustic > seed 간 표본 표준편차 및 scene CI 하한 > 0이다. 부가 항의 재현으로 기록한다.
- **Stop** 조건은 그 외다. 원래 +4.5 pt 바는 그대로다. 재현만으로 WIN 2나 test를 승인하지 않는다.
- 실행은 `queue/jobs/02_cycle13_seeds34.sh`. Fused를 대조군 best w에서 보조 보고한다.

## 관측 결과

| Seed | Control acoustic % | Twin acoustic % | Δ pt | 95% scene CI pt | Δ fused pt at control best w |
|---|---:|---:|---:|---:|---:|
| s0_ep4 | 41.82 | 42.80 | +0.98 | [+0.44, +1.53] | +0.66 [+0.32, +1.00] |
| s1_ep6 | 41.49 | 42.32 | +0.82 | [+0.40, +1.28] | +0.27 [-0.09, +0.63] |
| s2_ep6 | 42.03 | 43.01 | +0.99 | [+0.57, +1.38] | +0.38 [+0.08, +0.70] |
| s3_ep6 | 41.30 | 42.48 | +1.19 | [+0.62, +1.79] | +0.16 [-0.21, +0.51] |
| s4_ep6 | 42.30 | 43.52 | +1.22 | [+0.59, +1.84] | +0.13 [-0.33, +0.54] |

- 배운 점은 5개 seed 평균 **+1.04 pt**, 표본 SD **0.17 pt**, 양수 **5/5**, seed 평균의 paired scene CI **[+0.66, +1.43] pt**라는 점이다.
- 반증한 범위는 이 결과를 원래 +4.5 pt 바를 통과한 주효과로 보는 해석이다. 표의 seed 0은 ep4, 나머지는 ep6이다.
- 남은 불확실성은 fused와 다른 split으로의 전이다.
- 투자 판정은 **Go (auxiliary only)**다. 기준을 바꾸지 않고 부가 항으로 기록한다. Test는 승인하지 않는다.
