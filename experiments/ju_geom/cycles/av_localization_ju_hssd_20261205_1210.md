WIN: 0 | Cycle 26 Kill (3/3 seed 평가) | src: outputs/hssd_research/furnished_encoder_cycle26.json
Encoder 쪽 수정은 재현 가능한 이득이 약 +1 pt 이하였다 (`results/cycle13_seeds34_pairs.json`).
Furnished bank는 acoustic +19 pt lite / +26.9 pt full, predicted-vision fused +8.7 pt를 회복했지만 test-time 가구 형상이 필요하다 (`results/furnished_bank_cycle18.json`, `results/furnished_bank_full_cycle20.json`).
거친 주석은 약 30%, footprint box는 8%를 회복했고 큰 배치 오차에서 이득이 줄었다 (`outputs/hssd_research/{placement_replication_cycle24,box_bank_cycle21b,fidelity_ladder_cycle22}.json`).
따라서 (a) 강한 furnished 음향에서는 fusion 질문이 달라지는가, (b) floorplan bank로 학습한 encoder가 furnished 조건의 한계인가를 분리한다.

# Cycle 26 · Furnished retrieval에 적합한 encoder 학습

가설 (b)는 동료 encoder를 furnished-to-furnished retrieval에 맞추면 furnished bank의 acoustic R@1m이 오른다는 것이다. 저장된 train split 116 scene의 `E_o,C_o,N_o,xyz,yaw`만 query와 bank에 쓴다. 같은 scene batch의 위치 차이 ≤0.5 m 및 원형 yaw 차이 ≤15°인 **다른 render**들이 positive다. 자기 행을 분모·분자 양쪽에서 제외한다. 다른 positive가 없는 anchor는 loss에서 제외하고 batch의 다른 anchor에는 candidate로 유지한다. Shared tower Adam, 기존 colleague 초기값, `lr=1e-4`, `tau=.1`, batch 256, 6 epochs, seed 0·1·2, ep6 고정이다. 대조는 동결 colleague와 기존 Cycle 13 floorplan-twin control(seed 0 ep4, seed 1·2 ep6)이다.

`108736737_177263406`에서 Cycle 18/19 lite FP와 furnished acoustic, Cycle 20 full FP와 furnished acoustic 및 predicted-UnLoc fused(w=.15)를 같은 관측 질의로 평가한다. 표에는 동료 대비 paired query CI, 기존 control 비교 및 bank별 비용을 적는다. 동료 lite furnished 기준값은 **75.59%**다. Test는 실행하지 않는다.

학습 전 pose-only 점검에서 116 scene, 61,461 render를 확인했다. 무작위 256개 batch에서는 non-self positive가 있는 anchor가 2,342/61,437(3.8%)였고 전체 scene의 최대치는 4,157개 anchor였다. 학습 전 고정한 구성은 scene 내 무작위 128개 후보에 각 후보의 허용 positive 하나를 추가하고 중복을 제거해 최대 256개를 쓰는 것이다. 조건을 만족하는 후보라면 여러 positive를 모두 포함한다. Scene 전체에서 non-self positive가 없는 후보는 negative로만 기여한다. 이 batch 구성 차이도 기존 control과의 비교에서 밝힌다.

**Go**는 세 seed 각각 lite furnished acoustic gain ≥ +3.0 pt, paired query 95% CI 하한 >0, lite floorplan acoustic loss ≤3.0 pt다. 세 seed의 lite furnished 평균 Δ가 0 이하이면 **Kill**, 그 외 **Unknown**이다. Kill은 이 학습법이 기존 약 89% full / 76% lite 성능 상한을 움직이지 못했다는 근거로 해석한다. Go이면 WIN 1을 기본으로 하며, full furnished의 주지표 fixed-w fused도 세 seed 모두 양수 CI와 평균 Δ > seed 표본 SD, baseline 비교를 충족하면 WIN 2가 가능하다. Kill/Unknown은 WIN 0으로 기록한다. WIN 2 이상에서만 보고서 및 작은 JSON을 push한다.

GPU는 n1의 30분 연속 idle 증거가 있는 한 카드에서만 사용한다. 세 seed를 순차 학습하고 총 GPU 예약을 1시간 미만으로 제한한다. 학습 후 GPU를 반환하고 CPU 평가를 이어간다. 기존 5분 idle log와 live `nvidia-smi`, board 우선권 및 메시지를 확인한다.

2026-12-05 캠페인 실행 변경 (창우 지시). 현재 유휴(≤2 GB 및 <5%)이고 보드 인계가 확인된 n1 카드에 카드당 한 seed를 올린다. 가능하면 병렬 실행한다. 학습과 평가 설정 및 판정 기준은 위 등록을 따른다. GPU6의 J1부터 시작하며 추가 카드 인계가 없으면 보드에 기록한 카드 및 시간 예산 안에서 순차 실행한다.

## 캠페인 평가 결과

| Seed | Lite furnished % | Lite floorplan pilot % | Full floorplan % | Full furnished % | Full furnished fused w=.15 % |
|---|---:|---:|---:|---:|---:|
| 0 | 71.91 | 47.94 | 57.94 | 84.26 | 96.03 |
| 1 | 68.24 | 46.62 | 56.62 | 80.59 | 95.00 |
| 2 | 72.06 | 45.29 | 54.12 | 83.68 | 95.15 |

판정은 **Kill / WIN 0**이다. furnished 단독 학습의 관측 이득과 floorplan 손실을 최초 등록 기준으로 판정했다. Furnished 평가는 한 val 장면의 oracle bank에 한정된다.
