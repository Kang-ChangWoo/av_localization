WIN: 0 | 양방향 조건부 임베딩·가시영역 RIR 조건 모두 0±1(null; zero-init 버그 수정 후 재확인) | src: av_localization/experiments/ju_geom/results/ABLATION_TABLE.json
# av_localization_ju / HSSD — 연구 사이클 3·4 (2026-12-03 19:10 ~ 21:30 KST, 자율 모드, CPU만)

## 사이클 3: H3 "보이는 geometry를 조건으로 한 adapter가 가구 쿼리 embedding을 proxy 쌍둥이로 되돌린다"
- 설정: f(o_f, ray 11 + 신뢰도) → ô_t, 손실 = scene 내 InfoNCE + 코사인 회귀, train 쌍 3105개(시각 출력이 있는 pilot 6 scene만 가능), 선택 = val fused R@1m(bank, 쿼리만 적용). 대조군: ray 0, ray 셔플.
- 결과: 세 seed 모두 loss는 내려가지만(2.32 → 2.02) val fused는 73.2 → 72.4로 **단조 감소**, 기준 73.6을 한 번도 넘지 못해 초기값 선택(이득 0.0). 대조군은 실행 중이나 판정에 영향 없음.
- **판정: Kill.** 반증된 가설: "고정 embedding 위에서 쌍둥이 방향으로 옮기는 학습(선형이든 시각 조건 비선형이든)이 bank localization을 개선한다". 사이클 2의 선형 결과와 같은 패턴: 쌍 검색 지표는 좋아져도 bank 순위는 나빠진다. 쌍둥이 자체(81.2)와 "쌍둥이 쪽으로 학습된 이동"의 차이는 6 scene 일반화 한계와, 부분 이동이 bank 상의 다른 pose에 더 가까워지는 효과로 해석된다.

## 사이클 4: 병목 재진단 (학습 없음)
### A. 평가 신뢰도 (test 3 scene, 1472 쿼리)
| | val | test |
|---|---|---|
| scene별 R@1m (고정 w=0.10) | 73.2 / 60.0 / 83.5 | 55.4 / 75.4 / 59.0 |
| scene 간 폭 | 23.5 pt | 20.0 pt |
| scene-cluster bootstrap CI (수준) | [60.0, 83.5] | [55.4, 75.4] |
| 쿼리 단위 CI 반폭 | ±2.1 | ±2.5 |
| 3 scene으로 검출 가능한 최소 paired Δ (scene 이질성 sd 3 pt / 1 pt) | **4.5 / 1.5** | **4.5 / 1.5** |
→ 지금까지 "이득"으로 적은 +1.3~+2.2는 scene 이질성이 조금만 있어도 3 scene test로는 검출 한계 아래다. **평가 자체가 병목**이며, 모듈 비교 전에 test scene 수를 늘려야 한다.

### B. encoder 고유 해상도 (val, acoustic 단독, 가구 vs proxy 쌍둥이 쿼리)
| 쿼리 | R@0.5 | R@1 | R@2 | R@5 | 1~2 m 근접 실패 | >5 m 원거리 혼동 | 정답 top-1 / top-10 / top-50 | 정답 셀 yaw ≤30° |
|---|---|---|---|---|---|---|---|---|
| 가구 | 19.4 | 28.9 | 37.4 | 57.3 | 8.6% | **42.7%** | 5.1 / 23.6 / 50.3 | 75.9% |
| 쌍둥이 | 51.6 | 57.9 | 64.3 | 78.2 | 6.4% | **21.8%** | 28.4 / 60.6 / 81.7 | 85.4% |
→ geometry가 완전히 일치해도 실패의 대부분은 근접 오차가 아니라 **5 m 이상 떨어진 다른 장소와의 혼동**이다. 가구 불일치는 그 혼동을 두 배로 키운다. 즉 acoustic 표현의 한계는 "정밀도"가 아니라 "유일성(장소 구분)" 문제이며, 이는 fusion이나 adapter가 아니라 encoder의 학습 데이터·negative 설계 문제다.

### C. 데이터 현황 (저장소 실측)
- proxy RIR 밀집 bank(≥1000 position)가 있는 scene: **train 35개(161,582 position), val 18개(71,848)**. pilot은 그중 train 6 / val 3만 썼다. acoustic encoder 자체는 12 train scene의 8-way 후보로만 학습됐다.
- test: FP bank 17 scene 있으나 **Observed(가구) RIR은 3 scene뿐**. Observed 렌더 비용은 worker 기록상 RIR당 약 3.6 s(CPU) → scene당 244개 ≈ 15분/worker, 14 scene 확장은 CPU 몇 시간 수준. 단, 이 컨테이너에는 soundspaces/habitat 환경(원래 docker 이미지)이 없어 **여기서는 렌더 불가**.
- 시각 출력(UnLoc depth)은 pilot 9 scene에만 있고 체크포인트는 이 머신에 없다 → 시각을 쓰는 학습은 6 scene에 묶인다.

## 배운 것 / 반증 / 모르는 것 / 투자 판단
- 배운 것: (1) 고정 encoder 위의 fusion·adapter·조건화는 전부 소진했다(사이클 0~3). (2) 쌍둥이 oracle 상한 +7.6은 실재하지만 고정 embedding의 사후 보정으로는 회수되지 않는다. (3) 진짜 병목은 두 개다: **acoustic 표현의 장소 유일성**(원거리 혼동)과 **평가 해상도**(3 scene).
- 반증: H1(적응형 fusion), H2(선형 불변성), H3(시각 조건 불변성).
- 모르는 것: encoder를 35 train scene 밀집 bank(전체 bank negative)로 다시 학습하면 원거리 혼동이 줄어드는가. 쌍둥이 조건에서도 남는 oracle-w 여지 +7.6의 정체.
- 투자 판단: **현 가설(고정 encoder 위 fusion)에는 더 투자하지 않는다.** 근본적으로 다른 두 방향을 제안한다.
  1. **평가 확장(가장 큰 불확실성 제거, 저비용)**: test Observed RIR을 3 → 17 scene으로 렌더(HQ의 soundspaces 이미지 필요, CPU 수 시간). 이것 없이는 ±2 pt 수준의 어떤 주장도 할 수 없다.
  2. **acoustic encoder 재학습(데이터 병목)**: 35 train scene 밀집 bank를 전체 bank negative(원거리 혼동 직접 억제)와 (가구, proxy) 쌍둥이 쌍으로 학습. oracle 상한: fused +7.6, acoustic 단독 28.9 → 57.9. GPU 필요(현재 전 카드 사용 중, 2 h 유휴 규칙). Go/Pivot/Kill: 새 encoder의 val acoustic 단독 R@1m이 40 이상이면 Go, 32~40 Pivot, 32 미만 Kill(bank 사전 feature 추출 비용 ≈ 43만 RIR, NAS 읽기 ~260 GB가 선행 비용).
  3. 보조: 시각 ray 재가중(+1.3~+2.2)은 유지하되, 평가 확장 전에는 주장하지 않는다.

## 사이클 5 (즉시, CPU): 쌍둥이 oracle과 고정 w의 scene 이질성을 12 scene으로 확장
pilot train 6 scene의 cache와 training-cache 쌍둥이로 같은 oracle을 계산해 val 3 scene과 합쳐 9~12 scene의 scene-level 분포를 얻는다(encoder에는 in-sample인 점을 명시). 목적: +7.6 상한과 scene 이질성 sd의 추정 정밀도를 올려 방향 2의 가치를 더 정확히 재는 것. G/P/K 없음(측정 사이클).

## 사이클 5 결과 (2026-12-03 22:20 KST): 쌍둥이 oracle의 scene 분포, 9 scene
| split | scene | 시각 단독 | acoustic 가구 → 쌍둥이 | fused 가구 → 쌍둥이 (w=0.10) | 이득 |
|---|---|---|---|---|---|
| train | 108736722 | 60.5 | 31.7 → 67.6 | 83.5 → 89.3 | +5.8 |
| train | 107734449 | 49.3 | 37.5 → 68.9 | 75.7 → 82.7 | +7.0 |
| train | 108294870 | 50.3 | 32.7 → 57.7 | 76.8 → 79.8 | +3.0 |
| train | 102816729 | 39.7 | 23.5 → 67.0 | 63.6 → 77.2 | +13.5 |
| train | 108294537 | 35.4 | 27.3 → 58.2 | 61.1 → 71.2 | +10.0 |
| train | 104348010 | 44.3 | 22.8 → 54.0 | 67.8 → 80.0 | +12.2 |
| val | 102344457 | | | 73.2 → 78.3 | +5.1 |
| val | 105515448 | | | 60.0 → 76.2 | +16.2 |
| val | 108736737 | | | 83.5 → 87.1 | +3.5 |
- 9 scene 이득: **평균 +8.5, sd 4.7, 범위 +3.0 ~ +16.2** (train 6 scene은 encoder에 in-sample).
- 시각 단독이 약한 scene일수록 이득이 크다: train 6 scene에서 corr(시각 단독, 이득) = **−0.68**. 가구 불변 acoustic의 가치는 "시각이 못 푸는 scene"에 집중되며, 그런 scene이 test에 몇 개 들어가느냐가 결과를 좌우한다 → 평가 확장 필요성을 다시 뒷받침.
- 쌍둥이 acoustic 단독은 in-sample train에서도 54~69에 그친다(encoder 고유 유일성 한계는 과적합 문제가 아님).

## 사이클 6 계획 (CPU, 즉시): H4 "scene 내 다수 negative로 encoder를 재학습하면 원거리 혼동이 줄어든다"
- 병목: 표현의 장소 유일성(사이클 4-B). 상한: val acoustic 단독 28.9 → 57.9(쌍둥이), fused +7.6.
- 가장 단순한 기준선: 원래 encoder를 원래 레시피(8-way InfoNCE)로 같은 데이터·초기값에서 fine-tune(대조군).
- 처치: 같은 데이터(12 train scene의 training cache, 40,642 FP + 6,387 Observed 배열)에서 각 scene의 **모든 FP pose를 negative로 쓰는 scene 내 softmax**(배치당 최대 512)로 fine-tune. 동일 구조·초기값·τ·epoch.
- 선택: val 3 scene 밀집 bank의 acoustic 단독 R@1m(2 epoch마다). 보고: acoustic 단독, fused(w=0.10), 원거리 혼동(>5 m) 비율.
- **Go / Pivot / Kill**: val acoustic 단독 ≥ 36 (쌍둥이 격차의 1/4 회수) 이고 8-way 대조군보다 ≥ +3 → Go(35 scene 밀집 bank·GPU로 확장); 31 ~ 36 → Pivot(negative 설계보다 데이터 규모가 제한이라 판단, 밀집 bank feature 추출 비용 산정); < 31 또는 대조군과 동일 → Kill(학습 신호 설계는 병목이 아님; 입력 표현·마이크 배열 수준의 변화 또는 과제 재정의로 전환).
