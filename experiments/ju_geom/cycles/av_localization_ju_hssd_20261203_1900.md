WIN: 0 | 적응형 융합 gate·어댑터 변형 모두 고정 w와 동등(null) | src: av_localization/experiments/ju_geom/results/ABLATION_TABLE.json
# av_localization_ju / HSSD — 연구 사이클 2 (2026-12-03 18:10 ~ 19:00 KST, 자율 모드, CPU만 사용)

## 질문
사이클 1의 Pivot 판정에 따라: 고정 acoustic encoder의 embedding 공간에서 "가구 → proxy" 불일치를 **선형**으로 되돌릴 수 있는가?
가장 단순한 기준선(InfoNCE 선형 사상 P, 128×128, I로 초기화)과 음성 대조군으로 판단한다.

## 결과 (val 1704 / test 1472 쿼리, R@1m)
| 항목 | 값 |
|---|---|
| 음성 대조군: 쌍둥이 embedding 셔플, w=0.10 | 33.9 (시각 단독 55.2보다 21 pt 낮음, 최적 w = 0) → 사이클 1의 +7.6은 geometry 일치에서 온 것 |
| 가구→쌍둥이 이동 진단 (train/val) | 코사인 중앙값 0.78/0.76, 평균 이동이 설명하는 분산 3.4%/6.5%, 상위 8 주성분이 잔차의 48%/50% → 이동은 쿼리별로 다르고 저차원이 아님 |
| 고정 encoder의 scene 내 쌍둥이 검색 R@1m | train 63.5, val 53.4 (encoder가 이미 상당한 불변성을 가짐) |
| P (쿼리만) | 쌍둥이 검색 53.4 → 61.9로 오르지만 val fused 72.8 (−0.8), acoustic 단독 29.0 (변화 없음) |
| P (쿼리+bank) | val fused **74.8 (+1.2 [0.0, +2.5])**, acoustic 단독 28.9 → 31.6 |
| test 1회 (쿼리+bank, w=0.10) | **63.0 vs 63.1 (0.0 [−1.6, +1.6])**, acoustic 단독 24.5 → 25.3 |

## 판정: 선형 불변성 **Kill**
- 사전 기준(val +1~+3 = Pivot)에는 걸치지만 test로 옮겨가지 않았고, 진단이 이유를 설명한다: 가구가 만드는 embedding 이동은 쿼리(가구 배치)마다 달라서 쿼리와 무관한 선형 사상으로는 되돌릴 수 없다. 쌍둥이 oracle 상한 +7.6 중 선형으로 회수되는 양은 0이다.
- 반증된 가설: "고정 embedding 위의 선형/저랭크 보정으로 가구 불일치를 완화할 수 있다" (사이클 0의 저랭크 adapter 실패와 일치).

## 배운 것 / 아직 모르는 것
- 배운 것: 가구 불일치는 쿼리별 정보이므로, 그것을 아는 입력(가구를 보는 **카메라**)이 들어가야 되돌릴 가능성이 있다. 사이클 0의 V→A adapter는 bank fusion 목표로 6 scene에서 학습해 과적합했고, 쌍둥이 쌍(12 scene)으로 직접 감독한 적은 없다.
- 모르는 것: (i) 시각 ray를 조건으로 주면 o_f → o_t 회귀가 가능한가(가구가 보이는 만큼만이라도), (ii) encoder 고유 해상도(쌍둥이 acoustic 단독 57.9)의 원인이 bank 밀도·yaw 해상도·학습 scene 수 중 무엇인가.

## 사이클 3 계획 (CPU)
**가설 H3**: 보이는 geometry(예측 ray 11개 + 신뢰도)를 조건으로 한 비선형 adapter f(o_f, rays)가 쌍둥이 embedding o_t를 예측할 수 있고, 그 출력으로 bank를 검색하면 fused R@1m이 오른다.
학습: train 12 scene의 쌍, 손실 = scene 내 InfoNCE(쿼리 vs 쌍둥이들) + 코사인 회귀. 선택: val fused R@1m. 대조군: rays를 0으로 둔 같은 모델(용량 대조), rays 셔플(정보 대조). 상한: 쌍둥이 oracle 81.2.
**Go / Pivot / Kill (실행 전 고정)**: val fused 이득 ≥ +3 이고 두 대조군보다 ≥ +1 → Go(이후 encoder 수준 조건화를 GPU 여유 시 진행); +1 ~ +3 → Pivot; < +1 또는 대조군과 동일 → Kill. Kill이면 "고정 encoder 위에서는 acoustic 쪽 개선 불가"로 결론짓고, 다음 사이클은 encoder 재학습 비용 산정과 평가 신뢰도(test 3 scene의 scene 간 분산 60~83) 문제로 전환한다.
