WIN: 0 | Cycle 26b Pivot (3/3 seed 평가) | src: outputs/hssd_research/furnished_encoder_cycle26b.json

# Cycle 26b · Furnished 및 floorplan-twin 공동 학습

Cycle 26의 furnished 대비 floorplan bank trade-off를 검증한다. 기존 colleague 초기값과 shared tower를 쓰고 Cycle 26의 동일 장면 furnished-pairs contrastive batch와 Cycle 13의 furnished-query → floorplan-twin contrastive + λ=1 twin alignment batch를 하나의 Adam optimizer로 번갈아 학습한다. 각 epoch에서 두 종류의 batch를 1:1 교대하며 더 짧은 쪽은 같은 epoch의 shuffled batch 순서로 반복한다. 116 train scenes, seed 0·1·2, 6 epochs(ep6 고정), batch 최대 256, LR 1e-4, τ=.1. Test는 실행하지 않는다.

- Furnished R@1m은 Cycle 26과 동일 장면의 lite furnished bank에서 같은 seed의 Cycle 26 arm과 비교한다. Full furnished와 fixed-w fused 결과는 보조로 기록한다.
- Floorplan lite acoustic R@1m은 Cycle 13과 같은 19개 val scene macro 평균을 사용한다. 41.8%는 해당 프로토콜의 등록된 control 기준값이다. 19개 scene의 control 대비 paired scene CI를 함께 적는다.
- **Go**는 세 seed 모두 lite furnished가 대응 Cycle 26 seed −1.0 pt 이상이고, floorplan lite macro가 40.8% 이상일 때다. 어느 조건이든 미달하면 **Pivot**이다. 사용 가능한 seed가 부족하면 판정을 보류한다.
- 허용 손실 내 성능 보존만 확인하면 WIN 1까지다. Go에 더해 furnished R@1m의 대응 Cycle 26 대비 평균 향상이 seed 간 표본 SD를 초과하고 양쪽 baseline 비교가 있으면 WIN 2다. 기준 미달은 WIN 0이다.

## 캠페인 평가 결과

| Seed | Lite furnished % | Lite floorplan pilot % | Full floorplan % | Full furnished % | Full furnished fused w=.15 % | Floorplan lite19 macro % | Δ vs Cycle 26 furnished pt |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 73.38 | 58.38 | 65.88 | 90.15 | 95.59 | 41.14 | +1.47 |
| 1 | 76.03 | 59.12 | 65.15 | 88.24 | 95.88 | 41.57 | +7.79 |
| 2 | 74.56 | 57.21 | 67.35 | 89.12 | 95.15 | 40.00 | +2.50 |

판정은 **Pivot / WIN 0**이다. 두 bank의 동시 성능 보존 여부를 평가했다. Furnished 비교는 한 val 장면, floorplan 비교는 19개 장면 macro 평균이다.
