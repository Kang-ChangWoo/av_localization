WIN: 0 | 융합·어댑터 계열 추가 변형 null; 병목을 acoustic 장소 유일성으로 재지정 | src: av_localization/experiments/ju_geom/results/ABLATION_TABLE.json
# av_localization_ju / HSSD — 연구 사이클 6 (2026-12-03 22:30 ~ 23:30 KST, 자율 모드, CPU만)

## H4: "scene 내 다수 negative로 acoustic encoder를 fine-tune하면 원거리 혼동이 줄고 acoustic 단독 localization이 오른다"
- 병목(사이클 4-B): 표현의 장소 유일성(쌍둥이 쿼리로도 실패의 22%, 가구 쿼리는 43%가 5 m 이상 혼동).
- 설정: 동일 구조·동일 초기값(고정 encoder)·τ 0.07·lr 1e-4·10 epoch, 데이터 = 12 train scene의 acoustic training cache(40,642 FP + 6,387 Observed). 처치 = 각 scene의 모든 FP pose를 negative로 쓰는 softmax(배치당 ≤512, 쿼리 0.5 m·30° 이내 중복 pose는 무시). 대조군 = 원래 레시피(쿼리별 8 후보 InfoNCE).
- 선택: val 3 scene 밀집 bank acoustic 단독 R@1m(2 epoch마다). 사전 기준: ≥36 이고 대조군 대비 ≥+3 → Go; 31~36 → Pivot; <31 또는 대조군과 동일 → Kill.

## 결과 (val 1704 쿼리, 3 scene)
| | 초기(고정 encoder) | 처치 best (epoch 2) | 처치 epoch 10 | 대조군 8-way best | 대조군 epoch 10 |
|---|---|---|---|---|---|
| acoustic 단독 R@1m | 28.9 | **36.4** | 33.8 | 28.9 (epoch 0, 개선 없음) | 21.6 |
| fused w=0.10 R@1m | 73.6 | **74.8** | 72.1 | 73.6 | 66.6 |
| 원거리 혼동 (>5 m) | 42.7% | **38.0%** | 39.4% | 42.7% | 50.0% |
- 처치: +7.5 (acoustic), +1.2 (fused), 원거리 혼동 −4.7 pt. 대조군: 같은 데이터로 원래 손실을 더 돌리면 acoustic −7.3, fused −7.0, 원거리 혼동 +7.3 pt(8-way 과제에는 loss 0.07까지 과적합).
- 처치도 epoch 2 이후 val이 내려간다(12 scene 과적합). 짧은 fine-tune이 이 데이터 규모의 상한.

## 판정: **Go** (3 scene 기준: 36.4 ≥ 36, 대조군 대비 +7.5 ≥ +3)
- 반증된 가설: "원래 레시피의 데이터·학습을 더 하면 좋아진다"(오히려 나빠짐). 확인된 가설: negative 설계(장소 전체 softmax)가 장소 유일성 병목을 직접 건드린다.
- 단서: 상한(쌍둥이 acoustic 57.9, fused 81.2)의 1/4~1/6만 회수. 데이터 규모(12 scene)와 fine-tune의 한계.
- 평가 신뢰도 단서(사이클 4-A)에 따라 **3 scene 판정은 잠정**이며, 19 val scene lite 프로토콜(acoustic 단독, cell당 6 heading)로 재판정한다(진행 중: 16/19 scene feature 추출 완료).

## 사이클 7 계획 (CPU, 진행 중): H5 "train scene을 12 → 116으로 늘리면 더 오른다"
- 데이터: corrected_train_v1 FP 배열(positives + mined negatives; scene당 ≤3000 파일로 cap) + 모든 train Observed 쿼리 → 로컬 feature shard 추출 중(5/116 scene 완료, 예상 1~1.5 h).
- 설정: H4와 동일한 손실·구조·초기값, 6 epoch, 선택은 val 3 scene(동일), 판정은 19 scene lite macro R@1m.
- **Go / Pivot / Kill**: 19 scene lite macro R@1m이 H4 best 대비 ≥ +3 → Go(데이터 규모가 지렛대; GPU 확보 시 밀집 bank 전체로 scratch 재학습), +1 ~ +3 → Pivot(scene 수보다 scene당 negative 밀도·학습 길이 검토), ≤ +1 → Kill(이 구조에서 데이터 규모는 지렛대가 아님 → 입력 표현/구조로 전환).
- 음성 대조: 같은 116 scene에서 8-way 손실로 fine-tune(사이클 6 대조군의 규모 확장판)은 CPU 시간이 허용되면 추가.

## 19 val scene lite 재판정 (2026-12-04 00:40 KST) — **Go 확정**
lite 프로토콜(cell당 base heading 1개 → 6 heading, 0.2 m grid, acoustic 단독), 19 val scene, 쿼리 10,208개.
| encoder | pooled R@1m | scene macro R@1m | 원거리 혼동 (>5 m) | pilot 3 scene (lite) | Δ macro vs 고정 [scene-cluster 95% CI] | 개선 scene |
|---|---|---|---|---|---|---|
| 고정 encoder | 21.6 | 21.4 | 43.7% | 25.2 | — | — |
| scene 내 다수 negative, epoch 2 | **25.2** | **24.9** | **41.8%** | 31.5 | **+3.5 [+2.1, +4.7]** | **17 / 19** |
- 19 scene에서 scene-cluster CI가 0을 명확히 배제한다. 3 scene 전체 프로토콜의 +7.5는 lite에서 +6.3(pilot 3)으로 재현되고, 나머지 16 scene 평균 이득은 더 작지만(≈+3) 방향은 같다.
- 이것이 이 프로젝트에서 **처음으로 scene 수준 통계가 뒷받침하는 개선**이다. 지금까지의 fusion/adapter 이득(+1~2)은 어느 것도 이 기준을 통과하지 못했다.
- lite 프로토콜 보정: 고정 encoder가 pilot 3 scene에서 전체 프로토콜 28.9 → lite 25.2(heading 6개의 비용 ≈ −3.7 pt).

### 사이클 7 실행 메모 (2026-12-04 01:05 KST)
- 추출된 train bank는 scene당 **positive 배열만**(총 31,193 = 92 position × 4 base 정도; mined negative는 별도 namespace가 아니라 pilot과 같은 p2000000+ 밀집 bank에 들어 있어 첫 추출에서 제외됨). 따라서 지금 돌아가는 H5 arm은 "scene 12 → 116" 효과를 **scene당 negative ≈ 270개** 조건에서 재는 것이며, 사이클 6(scene당 ≈ 3,400개)보다 negative 밀도가 낮다. H5가 Kill/Pivot이면 이 혼입이 첫 번째 대안 설명이다.
- 보완: p2000000+ 밀집 bank를 scene당 ≤6,000 파일로 cap하여 별도 폴더(dense_feat_full)로 추출 중. 끝나면 "116 scene + 밀집 negative" arm을 추가한다.
- 대조 arm: 같은 116 scene에서 쿼리당 무작위 in-scene negative 7개(8-way 상당)로 fine-tune → "negative 수" 효과를 데이터 규모를 고정한 채 분리.
