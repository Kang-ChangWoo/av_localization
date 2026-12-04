WIN: 1 | 동료 encoder twin 오라클: acoustic 51.6→78.6(+27.0 [24.3,29.8]), fused 81.2→90.3 — scene 수가 gap을 못 줄임 | src: av_localization/experiments/ju_geom/results/twin_oracle_colleague.json
# av_localization_ju / HSSD — 사이클 10: 강한 encoder의 "가구 불일치" 상한 (2026-12-04 08:00 서버 시각, 사전등록)

## 병목
사이클 1~9 종합(…_0740.md): 융합 규칙은 닫혔고, 숫자를 움직인 것은 acoustic encoder의 장소 유일성뿐. 동료 116 scene encoder에서도 acoustic 단독 R@1m은 val 51.6 / test 40.9이고 5 m 초과 혼동이 33%다. 남은 질문은 **"이 acoustic 오류가 (a) 가구가 있는 실제 질의 RIR과 벽만 있는 평면도 bank 사이의 도메인 차이 때문인가, (b) 평면도 자체의 장소 모호성 때문인가"**이다. (a)면 acoustic 쪽 투자 여지가 남고, (b)면 데이터/bank 해상도 문제라 encoder 연구로는 풀리지 않는다.

## 오라클
사이클 1과 같은 twin 오라클: val 3 scene의 각 질의 RIR을 **같은 pose·heading의 평면도 렌더 twin**으로 바꿔 bank·vision·질의를 고정한 채 acoustic/fused R@1m을 다시 잰다. 고정 12 scene encoder에서는 acoustic 28.9→57.9(gap +29.0 [26.1, 32.0]), fused 상한 81.2였다. 이번엔 동료 encoder(관측 acoustic 51.6, fused 81.2)에서 같은 것을 잰다. CPU, 약 10분.

## 기준선·대조군
- 기준선: 동료 encoder, 관측 질의(= 현재 상태).
- 대조군: 사이클 1의 고정 encoder 수치(위). gap이 얼마나 줄었는지가 "116 scene 학습이 도메인 차이를 얼마나 흡수했는지"의 척도.

## 사전등록 판정 (acoustic twin gap, val 3 scene)
- **gap ≥ 20 pt** → Go: 도메인 차이가 여전히 지배적. 다음 가설은 acoustic 쪽 도메인 정합(새 학습 필요 → GPU 배정 후).
- **10 ≤ gap < 20** → Unknown: 절반쯤 흡수. 다음 선택은 평가 해상도 확장 이후로 미룬다.
- **gap < 10** → Kill(acoustic 쪽): 남은 오류는 장소 모호성/bank 해상도. encoder·융합 모두 종료하고 데이터·bank 쪽으로 질문을 바꾼다.

## 결과 (2026-12-04 08:20 서버 시각) — **Go**
val 3 scene, n=1704 query, 동료 116 scene encoder, bank·vision 고정.
| 질의 | acoustic R@1m | 5 m 초과 혼동 | fused (val w) | query별 신의 w 상한 |
|---|---|---|---|---|
| 관측(가구 있는 실제 질의) | 51.6 | 25.9% | 81.2 (w=.15) | 90.8 |
| **twin(같은 pose의 평면도 렌더)** | **78.6** | **9.4%** | **90.3** (w=.30) | 95.5 |
| gap (twin − 관측) | **+27.0 [+24.3, +29.8]** | −16.5 | +8.1 [+6.3, +9.9] (관측 w 고정 시) | |
| 참고: 고정 12 scene encoder(사이클 1) | 28.9 → 57.9, gap +29.0 [26.1, 32.0] | | → 81.2 | |

scene별 acoustic: 102344457 52.0→78.1, 105515448 44.4→76.0, 108736737 51.6→78.6 (세 scene 모두 +26~32).

### 해석
- **116 scene 학습은 가구 불일치를 전혀 흡수하지 못했다.** 고정 encoder → 동료 encoder로 가면서 관측 질의 +22.7, twin 질의 +20.7로 **두 도메인이 거의 같은 폭으로 올랐고 gap은 29.0→27.0으로 그대로다.** 즉 scene 수는 "평면도 장소 구별력"을 키웠을 뿐, "가구 있는 소리를 평면도 소리처럼 읽는 능력"은 건드리지 않았다.
- 남은 acoustic 오류의 절반 이상(51.6→78.6)이 도메인 차이이고, 먼 혼동(>5 m)의 2/3가 그 때문이다(25.9→9.4%). fused도 +8.1이 열려 있다 — 이는 사이클 2~9에서 융합 쪽으로는 한 번도 닿지 못한 크기다.
- 사전등록 기준 gap ≥ 20 → **Go: 다음 투자는 acoustic 쪽 도메인 정합(가구 불변성)**. 단, 사이클 3의 교훈(임베딩 공간 사후 사상은 query마다 달라 실패)이 있으므로, **임베딩이 아니라 입력 특징 수준**에서 어디가 깨지는지부터 오라클로 분해한다(사이클 11).
