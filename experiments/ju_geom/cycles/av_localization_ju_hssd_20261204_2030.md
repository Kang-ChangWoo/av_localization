WIN: 0 | Cycle 20 가구 포함 full bank와 예측 UnLoc 융합 사전등록 | src: outputs/hssd_research/furnished_bank_full_cycle20.json
# Cycle 20 · 실제 예측 vision을 쓰는 full pilot bank

가설은 Cycle 19의 bank 형상 일치 이득이 GT-depth proxy 없이도 유지된다는 것이다. 가장 작은 pilot val bank `108736737_177263406`에서 기존 좌표와 pose 순서를 고정하고 3,961개 셀 × base 000·010·020·030·040·050, 총 23,766개 RIR를 새로 얻는다. 동일한 furnished Observed scene과 RLR 설정을 사용한다. Cycle 20은 CPU nice 10이다. 시작 전 n1의 96 CPU slots 대비 load가 높아 8 workers를 쓴다. 출력 경로는 `outputs/hssd_research/furnished_bank_full/108736737_177263406/`이며 큰 파일은 이 경로에 연결한 n1 local1에 저장한다.

- 음향 bank는 동료 checkpoint의 학습 feature 설정으로 E·C·N을 캐시하고, 각 physical base의 여섯 channel rolls를 `recipe`/`assemble`로 배치해 36 headings를 평가한다. 대조군은 기존 full floorplan bank다.
- 시각은 `workspace/hssd_root/ReliabilityFusion/pilots/v1/score_cache/val/108736737_177263406`의 동결 epoch020 UnLoc 예측 ray scores다. 동일한 680개 query와 36개 heading을 사용한다.
- 주판정은 동료 encoder, 보조 비교는 `twin_s0_ep4`다. 기존 full val-3 floorplan grid에서 고른 모델별 weight를 `results/eval_colleague_ckpt_cycle13.json`에서 고정한다. 두 모델 모두 w=0.15다. 두 bank에서 acoustic R@1m, 이 고정 weight의 fused R@1m, w=0.15, 전체 w-grid 수치를 기록한다. 같은 query의 gain에 10,000회 paired query bootstrap 95% CI(seed 0)를 계산한다.
- 음성 대조는 두 encoder에서 floorplan twin query의 acoustic R@1m이 furnished bank로 바뀌면 떨어지는지 확인한다.

**Go**는 주판정의 fixed-w fused gain > 0이고 95% CI 하한 > 0이며 acoustic gain ≥ +10.0 pt이고 두 encoder의 twin 음성 대조가 감소하는 경우다. Cycle 19의 WIN 2 oracle에 predicted-vision 조건을 추가한 결과로 WIN 2를 유지해 보고서와 5 MB 이하 JSON을 푸시한다. 복제 단위는 여전히 Cycle 19의 세 scene이고 이번 full 비교는 그중 한 scene이다. Test-time floorplan에 가구 형상이 필요하다. 주판정 fused 또는 acoustic gain이 0 이하이면 **Kill**, 양수인 결과가 Go의 크기·신뢰구간·대조 조건을 충족하지 않으면 **Unknown**이다. 이 두 경우는 Cycle 20 WIN 0으로 기록한다. Test 평가 및 추가 렌더는 이번 실행 범위에서 제외한다.

## 비용 추정

Cycle 18/19 생산 로그 `outputs/hssd_research/furnished_bank/<scene>/run/status.json`의 실측은 `102344457` 4,017 RIR / 2,560.80 s / `105515448_173104512` 6,385 RIR / 4,014.69 s / `108736737_177263406` 3,961 RIR / 2,372.17 s이다. 합산 14,363 RIR / 8,947.66초(8 workers), **4.984 CPU-worker-seconds/RIR**이다. 아래 GB는 raw RIR, 개별 JSON receipt, feature NPZ의 실측 **0.740 MB/RIR**를 쓴 십진수 추정이다. Cycle 20 disk는 해당 scene 실측 **0.794 MB/RIR**를 썼다. Worker-hour는 두 acoustic threads를 가진 worker 단위다. Cycle 20의 기대 렌더 wall은 8 workers에서 **4.11 h**이고, CPU 평가 시간과 n1 부하 변동은 별도다.

| 범위 | 물리 RIR | CPU-worker-hours | 예상 GB |
|---|---:|---:|---:|
| Cycle 20 val full · 실행 | 23,766 | 32.90 | 18.88 |
| 나머지 val 16개 lite · 추정 | 57,020 | 78.94 | 42.17 |
| Test full `104862687_172226883` · 추정 | 10,134 | 14.03 | 7.49 |
| Test full `105515301_173104305` · 추정 | 33,024 | 45.72 | 24.42 |
| Test full `104862417_172226382` · 추정 | 39,210 | 54.28 | 29.00 |
| Test full 3개 합계 · 추정 | 82,368 | 114.03 | 60.92 |

나머지 val bank 셀 수는 `outputs/hssd_research/lite_val/<scene>.npz`의 xyz 배열 길이로 집계했다. `102344115` 779, `102344307` 3,207, `103997478_171030528` 3,569, `104348082_171512994` 1,998, `104862573_172226682` 4,058, `105515286_173104287` 8,798, `106366134_174226362` 3,349, `106366173_174226431` 2,777, `106879005_174887124` 2,517, `108294624_176710203` 3,781, `108294765_176710386` 1,665, `108294783_176710410` 3,315, `108294798_176710428` 3,160, `108736611_177263226` 4,053, `108736635_177263256` 3,413, `108736800_177263517` 6,581. Test 숫자는 기존 corrected test pilot bank index와 해당 candidate schedule의 물리 headings를 합했다. 두 확장은 창우의 결정을 기다린다.
