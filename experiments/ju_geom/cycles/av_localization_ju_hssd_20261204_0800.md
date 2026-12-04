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
