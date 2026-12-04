# av_localization_ju / HSSD — 사이클 16: 가구 민감 입력을 "버리면" gap이 줄고 장소 구별은 남는가 (2026-12-04 11:20 서버 시각, 사전등록)

## 병목 → 지금까지
가구 불일치 27 pt는 초기 에너지(51%)+엔벨로프(37%)에 있고 코히어런스는 거의 불변(7%)이다(사이클 11). encoder 손실·구조로는 1~2 pt 이상 못 줄였다(13, 15). 남은 encoder 쪽 질문은 하나: **가구에 민감한 입력 성분을 애초에 입력에서 제거하고 학습하면**, (a) gap(twin − 관측)이 줄고 (b) 장소 구별(관측 acoustic)은 얼마나 잃는가.

## 설계 (모두 무작위 초기화, 12 epoch, lr 1e-3, 61k 쌍, 공유 타워 대조 손실만; 사이클 13의 scratch control과 동일 레시피)
| arm(mask, bank·질의 동일 적용) | 남는 입력 |
|---|---|
| none (기준, 이미 있음: lite 38.0 / fused 50.1) | E + C + N |
| zero_early_E | E 후기 절반 + C + N |
| drop_N | E + C |
| drop_E | C + N |
| only_C | C |
- 평가: val-3 full에서 **관측 acoustic / twin acoustic / gap**, lite-19 acoustic·fused(사이클 14 판정기), scene CI(기준 none 대비).
- 음성 대조: zero_late_E는 gap을 거의 못 줄여야 한다(가구 효과가 초기 구간에 있으므로) — 시간이 남으면 추가.
- 학습 검증: con 손실 곡선·drift.

## 사전등록 판정
- 어떤 mask가 **gap을 ≥ 10 pt 줄이면서 관측 acoustic(val-3) 손실 ≤ 3 pt** → Go: "가구 불변 특징 설계"가 가능. 다음은 그 성분을 더 정교하게(시간창·주파수대) 다듬는 사이클.
- gap 감소와 acoustic 손실이 같은 크기로 움직임(즉 정보를 버려서 둘 다 떨어짐) → **Kill**: 가구 민감 성분 = 장소 정보 성분. encoder·특징 설계 종료, 데이터 측 결론 확정.
- 그 사이 → Unknown(명시).
