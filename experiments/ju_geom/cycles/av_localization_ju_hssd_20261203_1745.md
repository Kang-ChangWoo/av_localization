WIN: 1 | twin(평면도 렌더) 오라클로 acoustic 상한 측정(28.9→57.9, fused 81.2) — 가구 불일치가 상한의 대부분 | src: av_localization/experiments/ju_geom/results/oracle_twin*.json
# av_localization_ju / HSSD — 연구 사이클 1 (2026-12-03 17:45 KST 시작, 자율 모드)

## 가설
H1. 고정 encoder 위의 적응형·양방향 fusion이 가구 있는 장면의 floorplan localization을 개선한다.
- 2026-10-21 사이클에서 반증된 부분: 학습형 gate 4종(쿼리/후보/영역/rich) 전부 고정 w=0.10을 못 넘음(−0.4~−0.2).
  오디오 쪽 adapter·조건화 전부 효과 없음. 유일한 재현 이득은 시각 ray 재가중 +1.3~+2.2이며 오디오와 무관.
- 쿼리별 oracle w는 78.7(+15.6)이지만 방향 예측 불가(63% vs 다수결 58%) → 병목은 비율이 아니라 **acoustic representation**(정보/표현)으로 의심.

## 이번 사이클의 oracle 실험
val 1704 쿼리에서 가구 쿼리 RIR을 같은 pose의 proxy 쌍둥이 RIR로 바꿔 넣고, 고정 vision 점수와 섞었을 때의 R@1m을 잰다.
이것이 "완벽히 가구 불변인 acoustic 표현"이 지금 bank에서 줄 수 있는 상한이다. encoder·bank·vision·쿼리는 그대로. CPU로 실행(모든 GPU 사용 중, 공유 금지 규칙).
측정: acoustic 단독, w 곡선, val 최적 고정 w, 쿼리별 oracle w, 고정 w 실패 중 쌍둥이가 고치는 비율.

## Go / Pivot / Kill (실행 전 고정)
- 상한 이득(최적 고정 w 기준, 가구 → 쌍둥이) **< +5 pt → Kill**: acoustic 표현을 고쳐도 fusion에서 얻을 것이 적다. 시각 쪽 또는 후보 생성(coverage) 방향으로 Pivot 제안.
- **+5 ~ +10 → Pivot**: 표현 개선 가치는 있으나 proxy 쌍둥이가 필요한 학습(불변성 학습)이 데이터로 가능한지 먼저 검토.
- **≥ +10 → Go**: furnished→proxy 불변 acoustic 표현 학습(가장 단순한 기준선: 쌍둥이 쌍 InfoNCE/회귀 projection)을 다음 사이클 1순위로.
추가 기준: 쿼리별 oracle w 상한이 쌍둥이에서도 고정 w 대비 +10 이상 남으면 "gate 신호 부재" 가설을 쌍둥이 조건에서 재검토.

## 음성 대조군
- 쌍둥이 embedding을 쿼리 간 셔플한 acoustic 점수(정보 없음)로 같은 지표 계산 → 이득이 geometry 일치 때문인지 확인(다음 실행에 포함 예정).

## 결과 (2026-12-03 18:05 KST, val 1704 쿼리, R@1m)

| 쿼리 RIR | acoustic 단독 | 시각 단독 | 최적 고정 w | 고정 w R@1m | w=0.10 | 쿼리별 oracle w | 정답 셀의 acoustic 순위(중앙값) |
|---|---|---|---|---|---|---|---|
| 가구 (실제) | 28.9 | 55.2 | 0.10 | 73.6 | 73.6 | 85.3 | 49.5 |
| proxy 쌍둥이 (oracle) | 57.9 | 55.2 | 0.15 | **81.2** | 80.8 | 88.8 | 5.0 |

- 상한 이득 **+7.6 [+5.7, +9.6]** (고정 w 기준, paired bootstrap). 고정 w 실패의 48%를 쌍둥이가 고치지만 성공 88개는 깨진다.
- 쿼리별 oracle w의 여지는 쌍둥이에서도 +7.6 남는다(88.8 vs 81.2). 즉 "gate 신호 부재"는 가구 mismatch와 별개의 문제다.
- 쌍둥이 acoustic 단독이 57.9에 그친다(정답 셀 순위 중앙값 5). 같은 encoder·bank에서 geometry가 완전히 일치해도 1위를 못 잡는 경우가 많다 → 병목이 둘이다: (a) 가구 mismatch, (b) encoder의 고유 해상도.

## 판정: **Pivot** (+5 ~ +10 구간)
가구 불변 표현은 fusion에서 최대 +7.6의 가치가 있으나, 그 절반 이상은 encoder 자체 해상도 한계와 얽혀 있다. 다음 사이클은
(1) 음성 대조군(쌍둥이 embedding 셔플), (2) 고정 embedding 공간에서 가구→proxy 이동이 선형으로 설명되는지 진단(공통 이동 성분의 분산 비율),
(3) 가장 단순한 불변성 기준선: train 12 scene의 (가구, 쌍둥이) 쌍으로 InfoNCE 선형 projection을 학습해 val fused R@1m을 잰다.
G/P/K (3): val fused 이득 ≥ +3 → Go(비선형/encoder 재학습으로 확장), +1~+3 → Pivot(encoder 재학습은 GPU 여유 시), < +1 → Kill(선형 불변성 폐기, encoder 수준 재학습 비용 산정으로 전환).
