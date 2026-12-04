WIN: 1 | 116 scene fine-tune test fused 63.1→69.4(+6.2)이나 동료 기존 encoder(70.4)와 동등 — 진짜 기준선 발견; H6~H9 null | src: av_localization/experiments/ju_geom/results/test_eval_from_emb_three_encoders.json
# av_localization_ju / HSSD — 연구 사이클 7 (2026-12-04 00:10 ~ 01:30 KST, 자율 모드, CPU만)

## H5: "scene 내 negative fine-tune의 train scene을 12 → 116으로 늘리면 acoustic localization이 더 오른다"
- 데이터: 116 train scene 전부. 첫 추출이 p2000000+ 밀집 bank를 제외해 scene당 bank = positive 배열만(평균 ≈ 270개, 총 31,193), 쿼리 61,461개. 사이클 6(12 scene, scene당 ≈ 3,400 negative)과 negative 밀도가 다르다는 혼입을 사전에 기록함.
- 두 arm(동일 구조·초기값·τ·lr, 6 epoch, 선택은 val 3 scene 전체 프로토콜):
  - 처치: scene 내 모든 FP pose를 negative로 쓰는 softmax(≤512).
  - 대조: 쿼리당 무작위 in-scene negative 7개(8-way 상당) — 데이터 규모를 고정한 채 "negative 수" 효과를 분리.
- 사전 기준(19 scene lite macro R@1m, H4 best 24.9 대비): ≥+3 Go, +1~+3 Pivot, ≤+1 Kill.

## 결과 (epoch 1 체크포인트; arm은 6 epoch까지 계속 실행 중)
### val 3 scene, 전체 프로토콜 (acoustic 단독 / fused w=0.10 / 원거리 혼동)
| encoder | acoustic | fused | >5 m |
|---|---|---|---|
| 고정 | 28.9 | 73.6 | 42.7% |
| 사이클 6: 12 scene, 다수 negative (best ep 2) | 36.4 | 74.8 | 38.0% |
| **116 scene, negative 7개 (대조, ep 1)** | 42.1 | 76.9 | 34.1% |
| **116 scene, 다수 negative (처치, ep 1)** | **45.2** | **78.8** | **32.3%** |
쌍둥이 oracle 상한(fused 81.2, acoustic 57.9)까지 fused는 2.4 pt 남았다.

### 19 val scene lite 재판정 (10,208 쿼리, scene-cluster 95% CI)
| encoder | macro R@1m | Δ vs 고정 [CI] | 개선 scene | >5 m |
|---|---|---|---|---|
| 고정 | 21.4 | — | — | 43.7% |
| 12 scene 다수 negative | 24.9 | +3.5 [+2.1, +4.7] | 17/19 | 41.8% |
| 116 scene, negative 7개 | 30.8 | **+9.3 [+7.5, +11.1]** | 19/19 | 38.7% |
| 116 scene, 다수 negative | **34.9** | **+13.4 [+11.3, +15.6]** | 19/19 | 35.7% |

## 판정: **Go** (H4 best 대비 +10.0 ≫ +3; 대조 arm만으로도 +5.9)
- 분해: scene 12 → 116(negative 7개 고정) ≈ +9.3; 거기에 negative 7 → 수백 ≈ +4.1. 두 요인이 독립적으로 더해진다.
- 반증된 가설(사이클 6의 8-way 대조 결과와 함께): "원래 레시피가 나쁜 이유는 8-way 자체"가 아니다. 116 scene에서 무작위 in-scene 8-way는 +9.3을 낸다. 사이클 6의 8-way가 망가진 원인은 **mined hard negative(0.5~1 m 근접·같은 pose 60° yaw)** 로 보인다: 근접 hard negative는 bank 전체의 장소 유일성이 아니라 미세 구분에 encoder를 맞춘다. 이것은 가설이며 직접 대조(116 scene + mined hard negative)는 아직 없다.
- 배운 것: 이 프로젝트의 가장 큰 지렛대는 fusion이 아니라 **acoustic encoder의 학습 데이터 폭(scene 수)과 negative 설계**였다. 고정 encoder 위에서 한 모든 fusion/adapter 실험(사이클 0~3)의 이득은 이 한 번의 fine-tune(fused +5.2) 아래에 있다.
- 모르는 것: (i) 밀집 negative(scene당 수천)를 더하면 더 오르는가, (ii) epoch을 더 돌리면 과적합 없이 오르는가(6 epoch 진행 중), (iii) test 3 scene fused에서 얼마인가(아직 열지 않음), (iv) 이 encoder 위에서 적응형 fusion gate가 다시 의미를 갖는가(acoustic이 믿을 만해지면 비율 신호가 생길 수 있음).

## 다음 사이클 계획 (CPU)
- 사이클 7 마무리: 두 arm 6 epoch 완료 → best 체크포인트를 19 lite로 재판정 → **test 3 scene 1회**(acoustic 단독, fused; w는 val 3 scene에서 선택).
- **H6**: 116 scene + p2000000+ 밀집 bank(scene당 ≤6,000 파일, 추출 진행 중 51/116)를 negative로 추가. 기준(19 lite, many116 best 대비): ≥+2 Go, +0.5~+2 Pivot, ≤+0.5 Kill(negative 밀도 포화).
- **H7**(H6 뒤): 새 encoder 위에서 고정 w 재선택 vs 쿼리 gate 재시험(사이클 0의 gate 실패가 "acoustic 신뢰도 신호 부재" 때문이었다면 이제 바뀔 수 있음). 기준: val 3 scene fused ≥ +1.5 이고 19 lite와 무관(acoustic 단독 평가이므로) → test 1회.

### 진행 메모 (2026-12-04 02:50 KST)
- 처치 arm epoch 2: acoustic 49.2, fused **80.2**, 원거리 혼동 27.8% (상한 81.2까지 1.0 pt). 대조 arm은 epoch 2~4에서 acoustic 47.9~48.1, fused 78.2~79.0으로 정체.
- 밀집 bank 추출 116/116 완료(오류 0). **H6 arm 시작**: 116 scene, positive bank + 밀집 p2000000+ 배열 scene당 ≤2,000개 추가(RAM 제약으로 float16 적재), step당 negative 512개는 동일(더 큰 pool에서 표본). 기준은 위 H6 항목(19 lite, many116 best 대비 ≥+2 Go / +0.5~+2 Pivot / ≤+0.5 Kill). GPU는 여전히 전부 사용 중(2 h 유휴 카드 없음) → CPU.

### 19 scene lite 재판정, best 체크포인트 (2026-12-04 03:40 KST)
| encoder (val 3 scene 선택) | lite macro R@1m | Δ vs 고정 [scene-cluster CI] | 개선 scene | >5 m |
|---|---|---|---|---|
| 고정 | 21.4 | — | — | 43.7% |
| 116 scene, negative 7개, best ep 3 | 36.1 | +14.7 [+12.7, +16.9] | 19/19 | 34.3% |
| **116 scene, 다수 negative, best ep 2** | **39.1** | **+17.7 [+14.7, +20.7]** | 19/19 | **31.3%** |
- 대조 arm은 6 epoch 종료(best ep 3; 이후 완만한 하락). 처치 arm은 ep 3~4에서 ep 2 아래(acoustic 48.0~48.5, fused 79.3~79.8)로 과적합 시작 → ep 2가 best로 확정될 가능성이 큼.
- negative 수의 순효과(데이터 규모 고정): lite macro +3.0, val acoustic +1.1, val fused +2.0, 원거리 혼동 −3.5 pt.

### 사이클 8 중간 (2026-12-04 04:20 KST): H6 밀집 negative, H7 gate 재시험
| encoder | val acoustic / fused (3 scene) | 19 lite macro R@1m | Δ vs 고정 [CI] |
|---|---|---|---|
| 116 scene 다수 negative, best ep 5 (사전 규칙: val acoustic) | 50.5 / 78.9 | **40.5** | +19.0 [+16.2, +22.1] |
| 116 scene 다수 negative, ep 2 (fused 최고 80.2) | 49.2 / 80.2 | 39.1 | +17.7 |
| **H6**: + 밀집 negative(scene당 ≤2,000 추가, step당 512 표본), best ep 2 | 50.5 / 78.9 | 39.5 | +18.1 |
- H6 vs many116 best: lite macro **−1.0** → 사전 기준(≥+2 Go / +0.5~+2 Pivot / ≤+0.5 Kill)으로 **Kill(잠정; H6 epoch 3~6 진행 중, best가 바뀌면 갱신)**. step당 negative 수가 512로 같아서 pool만 커진 효과는 없다는 해석. 더 큰 step당 bank(≥2,048)는 CPU 비용 4배라 보류.
- **H7**: 새 encoder(ep 2 embedding) 위에서 고정 w(val 선택 0.10) test fused **68.1**(고정 encoder 63.1 대비 +5.0). 쿼리 gate 3 seed 67.8 / 68.1 / 68.0(평균 −0.1), 후보 gate 첫 seed 68.1(0.0) → acoustic이 좋아져도 적응형 비율은 이득 없음(사이클 0 결론 유지).

## 사이클 7 마감: test 1회 (2026-12-04 04:55 KST; 3 test scene, 1,472 쿼리, 전체 프로토콜, w는 각 encoder의 val 3 scene에서 선택)
| encoder | val w | test fused R@1m | test acoustic 단독 | 원거리 혼동 | scene별 fused (104862417 / 104862687 / 105515301) |
|---|---|---|---|---|---|
| 고정 encoder (사이클 0 헤드라인) | 0.10 | 63.1 | 24.5 | 47.1% | 55.4 / 75.4 / 59.0 |
| **116 scene, 다수 negative, best ep 5** | 0.05 | **69.4 (+6.2 [+4.2, +8.3])** | **43.1 (+18.6 [+16.0, +21.3])** | **31.3%** | 63.6 / 79.5 / 65.3 |
| 116 scene, negative 7개, best ep 3 | (평가 중) | | | | |
- fused는 w=0.10이면 70.0이지만 val 선택 규칙(0.05)을 따른 69.4를 공식 수치로 둔다. 3 scene 모두 개선(+8.2 / +4.1 / +6.3).
- 참고: 사이클 0에서 고정 encoder 위의 모든 fusion·adapter 모듈은 test +1.3~+2.2(3 scene 검출 한계 아래)였다. encoder 쪽 한 번의 fine-tune이 fused +6.2(CI가 0을 명확히 배제), acoustic 단독 +18.6을 낸다.
- H7 최종: 새 encoder 위 쿼리 gate 평균 −0.1, 후보 gate 평균 −0.2(3 seed) → **Kill**. "acoustic이 믿을 만해지면 적응형 비율이 의미를 갖는다"는 가설도 반증됨. 적응형 fusion은 이 과제에서 어느 encoder 위에서도 고정 비율을 넘지 못했다.

### 가장 강한 단순 기준선 발견 (2026-12-04 06:10 KST): 동료의 전체 scene encoder
- `AcousticContrastive/full_scene_v1/runs/energy_coherence_envelope_seed42/best.pt`: 동료가 **116 train scene 전체**로 원래 레시피(8-way mined negative, 입력 = energy+coherence+**envelope**, GPU, best = epoch 3)로 학습한 encoder가 이미 존재했고, 19 val scene 밀집 bank(전체 36 heading 프로토콜)에서 acoustic 단독 R@1m 44.6(pooled) / 44.4(scene macro)를 기록해 두었다(`dense_val_best_last_v1/summary.json`, test 미접근).
- pilot v1의 fusion 헤드라인(63.1)은 이 모델이 아니라 **12 scene 모델**(acoustic_fresh_v1) 위에서 계산된 것이었다. 즉 사이클 0의 "고정 encoder"는 사용 가능한 가장 좋은 encoder가 아니었다.
- 동료 모델을 내 프로토콜로 직접 평가(pilot 3 val scene): **val fused 81.2 (w=0.15; w=0.10이면 80.5), acoustic 단독 51.6** — 내 116 scene fine-tune best(ep5: 78.9~79.0 / 50.5, ep2: 80.2 / 49.2)와 같거나 약간 높다. 19 scene lite 비교는 진행 중.
- 해석(잠정): 사이클 7의 큰 이득은 "scene 수 12 → 116"이 거의 전부이며, 이는 동료가 이미 확보한 것이다. scene 내 다수 negative 설계의 **순효과는 같은 데이터 규모의 동료 모델과 비교했을 때 0에 가깝다**(fused 기준 −1~−2, lite 기준 아래 표). 사이클 7의 과학적 기여는 (i) 이 사실을 분해해 보인 것, (ii) 12 scene에서 8-way mined negative가 왜 망가지는지(근접 hard negative) 가설, (iii) 19 scene 판정 도구이지, 새로운 encoder 성능이 아니다.
- 조치: 이후 모든 encoder 비교의 기준선은 동료의 full_scene_v1 best로 바꾼다. 그 모델의 test fused(1회)를 위해 test bank embedding을 생성 중이다.

### 19 val scene lite, 동료 전체 scene encoder와의 paired 비교 (2026-12-04 04:05, 서버 시각)
| encoder | lite macro R@1m | Δ vs 동료 [scene-cluster CI] | 동료보다 나은 scene |
|---|---|---|---|
| 동료 full_scene_v1 best (116 scene, 8-way mined, +envelope, GPU) | 38.6 (pilot 3: 45.5) | — | — |
| 고정(12 scene) encoder | 21.4 | −17.2 [−19.7, −14.6] | 0/19 |
| 내 116 scene, 다수 negative, best ep 5 (CPU fine-tune) | **40.5** | **+1.9 [+0.3, +3.5]** | 14/19 |
| 내 116 scene + 밀집 negative, ep 2 | 39.5 | +0.9 [−0.7, +2.4] | 13/19 |
- 결론: 같은 scene 수에서 scene 내 다수 negative fine-tune은 동료의 원래 레시피 모델을 acoustic 단독으로 **+1.9(CI가 간신히 0 배제)** 앞서고, val 3 scene fused에서는 동료가 1~2 pt 앞선다(81.2 vs 79~80). 즉 **동등 수준**이며, 사이클 7의 +19(고정 대비)는 거의 전부 scene 수의 효과다. 사이클 7 보고서의 "Go"는 "데이터 규모가 지렛대"라는 뜻으로는 유지되지만, "새로운 학습 설계의 기여"로는 **Pivot**으로 정정한다.
- 남은 일: 동료 모델 test fused 1회(진행 중) → 세 encoder(고정 / 동료 / 내 fine-tune)의 test 표로 사이클을 닫는다.

### 사이클 7/8 마감: 세 encoder의 test 1회 평가 (2026-12-04 04:50, 서버 시각)
w는 각 encoder의 **val 3 scene**에서 고른 값을 그대로 적용(test는 encoder당 1회). vision은 동일한 캐시 점수. n=1472 query.
| encoder | w(val) | test fused R@1m | test acoustic R@1m | 5 m 초과 오류 | Δfused vs 고정 [CI] | Δacoustic vs 고정 [CI] |
|---|---|---|---|---|---|---|
| 고정 12 scene encoder (파일럿 헤드라인) | 0.10 | 63.1 | 24.5 | 47.1 | — | — |
| **동료 full_scene_v1 (116 scene, 8-way mined, +envelope)** | 0.15 | **70.4** (w=.10: 69.8) | 40.9 | 33.3 | +7.3 [+5.4, +9.3] | +16.4 [+13.8, +19.1] |
| 내 116 scene 다수 negative fine-tune ep5 (사이클 7) | 0.05 | 69.4 (w=.10: 70.0) | **43.1** | 31.3 | +6.2 [+4.2, +8.3] | +18.6 [+16.0, +21.3] |
| 내 ep5 vs 동료 (paired) | | **−1.1 [−3.0, +0.8]** | **+2.2 [−0.5, +4.9]** | | | |
- **판정: 동등(parity).** 사이클 7의 fine-tune은 동료의 기존 116 scene encoder와 test에서 fused −1.1, acoustic +2.2로 둘 다 CI가 0을 포함한다. 19 val scene lite(+1.9 [+0.3,+3.5])까지 합치면 "acoustic 단독은 아주 약간 낫고, fused는 같다". 따라서 **사이클 7의 +6.2는 새로운 학습 설계의 기여가 아니라 scene 수(12→116)의 기여**이며, 동료가 이미 확보한 것이다. 사이클 7 보고서의 Go 판정을 **Pivot으로 정정**한다(문서상 수정 완료).
- 파일럿 보고서(REPORT_hssd_fusion_2026-10-21)의 헤드라인 63.1은 **약한 12 scene encoder** 기준이었다. 동료의 encoder를 그대로 꽂으면 같은 고정 w 융합으로 70.4가 나온다. 이후 모든 fusion 실험의 기준선은 70.4여야 한다.

### H7(강한 encoder 위의 학습 gate) — Kill
emb_many116(중간 epoch, 고정 w=.10 test 68.1) 위에서 query gate / candidate gate를 seed 3개씩 재학습(drift 로그로 학습 확인: 0.4→1.5).
| gate | seed0 | seed1 | seed2 | 고정 w 대비 |
|---|---|---|---|---|
| query gate | 67.8 | 68.1 | 68.0 | −0.3 / 0.0 / −0.1 |
| candidate gate | 68.1 | 67.4 | 68.1 | 0.0 / −0.7 / 0.0 |
| 1:1 고정 | 57.9 | | | −10.2 |
- encoder가 강해져도 adaptive gate는 고정 w와 같다. 사이클 2~5의 결론이 encoder를 바꿔도 유지됨 → **Kill**.
- 상한(oracle) 재측정: query별 최적 w를 신이 알려줄 때 test fused는 고정 12 scene 63.1→78.8(+15.7), many116 68.1→82.3(+14.3). **상한은 encoder가 좋아져도 줄지 않는다**(약 +14~16). 그러나 그 방향(소리를 더 믿어야 하는지)은 특징으로 예측이 안 된다(사이클 2: 정확도 57% vs 다수결 58%). 즉 "큰 상한, 닿을 수 없는 상한"이 다시 확인됨.

### H8 사전등록 (2026-12-04 05:10): "고정 **선형** z-score 합이 한계인가" — 학습 없는 결합 규칙 비교
- 가설: 사용자의 원 질문("고정 비율 fusion이 문제")을 가장 강한 encoder(동료, 70.4) 위에서 마지막으로 점검한다. 학습 gate는 모두 Kill이었으므로, 이번엔 **학습이 필요 없는 결합 규칙**만 본다: min-max 정규화, 순위 정규화, 역순위 융합(RRF), vision top-K 안에서만 acoustic 재표준화, yaw-주변화 확률 곱, vision margin 1-feature 하드 gate.
- 각 규칙의 단일 하이퍼파라미터는 val 3 scene에서 선택, test는 규칙당 1회.
- 판정 기준: 어떤 규칙이든 선형 합(70.4)을 test에서 **+4.5 pt 이상**(3 scene 검출 한계) 앞서면 Go, 아니면 **Kill** — 이 경우 "고정 비율" 자체는 더 이상 연구 대상이 아니라고 결론.
- 병행: 동료 encoder의 train/val 임베딩을 덤프 중(약 1.5 h, CPU). 끝나면 유일하게 양의 효과가 있던 **vision ray 재가중(stage3)**을 70.4 기준선 위에서 재검(H9). 사전등록: test +4.5 이상이면 Go, 0~4.5면 "방향은 맞지만 3 scene으로는 판정 불가(Unknown)", ≤0이면 Kill.

### H8 결과 — Kill (2026-12-04 05:35, 서버 시각)
학습 없는 결합 규칙 7종. 하이퍼파라미터는 val 3 scene에서 선택, test 1회. Δ는 선형 z-score 합 대비, [ ]는 query bootstrap 95% CI.
| 규칙 | 고정 12 scene encoder: test | Δ | 동료 116 scene encoder: test | Δ |
|---|---|---|---|---|
| 선형 z 합 (기준) | 63.1 (w=.10) | — | 70.4 (w=.15) | — |
| min-max 정규화 합 | 63.0 | −0.1 [−0.9,+0.7] | 69.9 | −0.5 [−1.4,+0.3] |
| 순위 정규화 합 | 58.9 | −4.2 [−6.1,−2.4] | 66.9 | −3.5 [−5.2,−1.8] |
| 역순위 융합(RRF, k=60) | 56.0 | −7.1 [−9.0,−5.1] | 67.7 | −2.8 [−4.5,−1.1] |
| vision top-300 셀 안에서 acoustic 재표준화 | 62.5 | −0.6 [−1.3,+0.1] | 69.4 | −1.0 [−2.2,+0.1] |
| yaw 주변화 확률 곱 (T=0.3) | 42.1 | −21.1 | 58.0 | −12.4 |
| vision margin 1-feature 하드 gate | 62.9 | −0.2 [−0.9,+0.5] | **70.7** | **+0.3 [−0.2, +0.7]** |
- 어떤 규칙도 사전등록 기준(+4.5)에 근접하지 않음. 최고는 하드 gate +0.3(CI가 0 포함). 순위 기반·확률 곱은 명백히 나쁨(z-score의 크기 정보를 버리면 손해).
- **결론: "고정 선형 z-score 합"은 한계가 아니다.** 사이클 2~5(학습 gate), H7(강한 encoder 위 gate), H8(비학습 규칙)이 세 encoder에서 일관되게 0이므로, 융합 규칙 자체를 연구 대상에서 제외한다(Kill).

### H6(밀집 negative) 및 seed 재현 — 중간 판정 (2026-12-04 06:55, 서버 시각)
val 3 scene(1704 query) acoustic R@1m / fused(w=.10) 곡선. 모두 CPU, 116 scene.
| epoch | seed 0 (사이클 7) | seed 1 | H6 밀집 negative(+최대 2000/scene) |
|---|---|---|---|
| 0 (고정) | 28.9 / 73.6 | 28.9 / 73.6 | 28.9 / 73.6 |
| 1 | 45.2 / 78.8 | 47.9 / 78.1 | 47.8 / 78.3 |
| 2 | 49.2 / 80.2 | 48.7 / 78.3 | **50.5** / 78.9 |
| 3 | 48.0 / 79.8 | (진행 중) | 48.8 / 79.9 |
| 4 | 48.5 / 79.3 | | 48.6 / 79.9 |
| 5 | **50.5** / 78.9 | | (진행 중) |
| 6 | 48.7 / 79.5 | | |
- 세 run 모두 epoch 2 이후 acoustic 48~50.5에서 **정체**하고 epoch 간 요동이 ±1.5 pt이므로, val 3 scene으로 "best epoch"를 고르는 것 자체가 잡음 수준이다(그래서 19 scene lite 판정기가 필요했다).
- **H6: Kill.** 밀집 negative는 정체 수준을 바꾸지 못했고, 19 scene lite에서 best(ep2)가 seed-0 best(ep5)보다 −1.0 [−2.6,+0.6]. 남은 epoch 5~6은 참고용으로만 완주시킨다.
- **seed 분산:** seed 1은 seed 0을 매 epoch ±1 pt 이내로 따라간다 → 사이클 7의 수치는 seed 요행이 아니다(단, 두 seed 모두 동료 encoder와 동등이라는 결론은 그대로).

### H9 결과 — vision ray 재가중을 동료 encoder(70.4) 위에서 재검: Kill (2026-12-04 07:35, 서버 시각)
학습 확인: drift 2.0→4.8(15 epoch), val 80.5→80.8~81.3. test 1회.
| 기준/변형 | test R@1m | Δ vs 복원 ray 고정 w(69.8) | Δ vs 캐시 vision 고정 w(70.4) |
|---|---|---|---|
| 1:1 | 65.1 | | −5.3 |
| 고정 w=.15 (캐시 vision) | 70.4 | | — |
| 고정 w=.15 (복원 ray, 학습 변형과 같은 입력) | 69.8 | — | −0.6 |
| ray 재가중 seed 0 / 1 / 2 | 70.4 / 70.3 / 69.6 | **+0.7 / +0.5 / −0.1** (평균 +0.4) | 0.0 / −0.1 / −0.8 |
- 고정 encoder 위에서 +1.5~2.7이던 효과가 강한 encoder 위에서는 +0.4(평균)로 줄고, 캐시 vision 기준선과 비교하면 0 이하. 사전등록 구간(0~4.5)에 걸치지만 실질적으로 **Kill**: acoustic이 강해질수록 vision 쪽 재가중의 여지가 사라진다.
- 부수 관찰: 동료 encoder에서는 1:1 융합의 손해가 −5.3으로 줄었다(고정 12 scene encoder: −11.5). acoustic이 좋아질수록 비율 선택의 중요성 자체가 줄어든다 — 사용자의 원 질문("고정 비율이 문제")에 대한 가장 직접적인 답.
