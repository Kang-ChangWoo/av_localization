WIN: 2 | Furnished bank oracle, 예측 UnLoc full acoustic +26.91 pt, fused +8.68 pt | src: av_localization/experiments/ju_geom/results/furnished_bank_full_cycle20.json

# HSSD 논문 진행 현황

## 핵심 연구 방향과 Proposal

**Furniture-aware acoustic candidate matching for audio–visual floorplan localization.** 가구가 있는 장면에서 얻은 음향 질의를 구조만 담은 floorplan 후보 bank에 대조하면 정답 위치에서도 임베딩이 어긋난다. 같은 위치의 floorplan twin을 질의로 넣었을 때의 acoustic R@1m 차이는 **23.4–27.0 pt**다. (`results/eval_colleague_ckpt_cycle16.json`, `results/twin_oracle_colleague.json`)

개발 중인 방법은 관측 RGB·depth에서 얻는 가구 단서로 floorplan 후보 임베딩을 조건부 보정한다. 시각 정보가 음향 후보 점수 자체를 바꾸므로 마지막 점수 융합과 구별된다. 배포 입력은 평면도와 관측 RGB·음향이며 실제 가구 배치나 mesh는 oracle에서만 사용한다. 검증 순서는 oracle 단서의 유효성, RGB로 예측한 단서의 유효성, 고정 융합 대비 fused R@1m와 단서 제거 ablation이다.

## 주장 범위: 앞세울 것 / 범위 축소 / 부록·한계로 보낼 것

- **앞세울 것.** 가구가 있는 음향 질의와 구조만 있는 후보 bank의 불일치를 같은 위치의 floorplan twin oracle로 진단한다. 입력 특징 교체 실험에서는 에너지(특히 초기 구간)와 엔벨로프에서 격차의 대부분이 회복됐다. (`results/twin_oracle_colleague.json`, `results/twin_feature_hybrid.json`)
- **Furnished-bank oracle.** HSSD pilot validation 3장면의 lite 평가에서 동결 동료 encoder와 학습 시드 3개의 control·twin 체크포인트 6개로 이득을 확인했다(Cycle 19). 그중 1장면에서는 동일한 체크포인트로 36개 heading과 예측 UnLoc vision을 쓰는 full protocol에서도 이득을 확인했다(Cycle 20). 두 비교 모두 실제 가구 형상을 bank에 넣었고, floorplan twin 질의를 쓴 역방향 대조도 함께 제시한다. (`results/furnished_bank_cycle19.json`, `results/furnished_bank_full_cycle20.json`)
- **주석 비용 분석.** Fidelity ladder는 가구 형상의 정밀도, 배치 오차, 목록 누락에 따라 furnished 이득을 얼마나 회복하는지 비교한다. 한 장면에서 필요한 주석 수준을 가늠하는 근거로 쓰고, 실제 주석 시간과 장면 간 전이는 검증 과제로 남긴다. 10 cm 배치 오차의 허용 판독은 동결 동료 encoder에서만 통과했고 비교 체크포인트 6개는 모두 미달했다. (`results/fidelity_ladder_cycle22.json`, `results/placement_replication_cycle24.json`)
- **범위 축소.** 주장은 HSSD의 평가 조건으로 한정한다. 주지표는 acoustic R@1m, 보조지표는 fused R@1m이다. Furnished-bank 이득은 실제 가구 형상을 사용하는 oracle 결과로 해석한다. 동료 encoder와의 비교는 기준선으로 보존하고, 동료 encoder 추월은 논문 주장과 GPU 투자 목표에서 제외한다. 모든 기준선을 이기기 위한 추가 GPU 실험도 중단한다. (`results/test_eval_from_emb_three_encoders.json`)
- **부록·한계.** Fusion rule·gate·adapter의 부정적 결과 전체(Cycles 2–9, 25)와 encoder 쪽 부정적 결과 전체(Cycles 12, 13, 15, 16, 17)를 부록에 싣는다. 기존 test의 3장면과 반복 사용, lite fused의 GT-depth vision proxy 판정, 동일 배치 재렌더링의 비결정성(동결 동료 encoder의 acoustic R@1m SD 1.78 pt, 약 2 pt), 구조 bank와 native furnished stage의 차이를 한계에 명시한다. (`results/fusion_rules_colleague.json`, `results/fusion_furnished_cycle25.json`, `results/test_eval_from_emb_three_encoders.json`, `results/placement_replication_cycle24.json`)
- **보고 원칙.** 논문에 제시하는 모든 설정에서 전체 시드와 실행 결과를 보고한다. 가장 좋은 시드나 실행만 골라 대표값으로 삼지 않는다. 주장과 충돌하는 결과도 관련 주장과 함께 공개하고, 기록에서 확인한 수치만 사용한다.

## 가장 중요한 학술적 성과

| 비교 | 확인한 결과 |
|---|---|
| Furnished bank, Cycle 18–19 | 동료 encoder의 lite acoustic **+18.97 / +23.90 / +36.25 pt**. Pilot val 세 장면에서 acoustic과 GT-depth proxy fused가 같은 방향이다. 세 학습 seed에서 control·twin 두 가지씩 총 여섯 checkpoint가 재현을 뒷받침했다. (`results/furnished_bank_cycle18.json`, `results/furnished_bank_cycle19.json`) |
| Full protocol, Cycle 20 | 한 pilot val 장면의 예측 UnLoc vision 및 전체 heading에서 acoustic **+26.91 pt** [22.94, 30.74], fused **+8.68 pt** [6.32, 11.03]. 세 학습 seed의 여섯 checkpoint와 역방향 twin 대조에서 방향을 확인했다. **WIN 2 oracle**이다. (`results/furnished_bank_full_cycle20.json`) |

## 선행연구와 독창성 (초안)

가구·칸막이가 빠진 평면도는 음향 전파 예측과 위치 추정을 바꾼다. Auris는 이 문제를 이동 수신기의 알려진 자세에서 **외부 음원 위치**를 찾는 과제로 정량화했다. 추론 중 누락 형상을 Gaussian primitive로 음원 후보와 함께 최적화하고, 시뮬레이션에서는 실제 누락 물체를 포함한 상한도 비교했다. Real Acoustic Fields(RAF)는 같은 방의 가구 유무에 따른 실측 RIR과 합성 파형 차이를 보여줬다. 저주파 잔향 연구도 가구의 물리적 영향을 다뤘다. AcousticAgent는 가구를 포함하는 평면도 기반 다실 RIR 합성과 음원 방 분류를 다뤘다. [Auris §4](https://arxiv.org/html/2612.02041v1#S4), [RAF 부록 A.1](https://arxiv.org/html/2403.18821v1#A1.SS0.SSS0.Px3), [가구와 잔향 시간](https://doi.org/10.1016/j.buildenv.2022.109480), [AcousticAgent §3–4](https://arxiv.org/html/2610.22936v2#S3)

우리의 기여 후보는 능동 반향으로 **관측자 자신의 위치**를 추정할 때 가구가 후보 bank의 검색 성능을 얼마나 바꾸는지 정량화한 것이다. HSSD pilot validation에서 같은 furnished 질의와 후보 격자에 구조-only bank와 GT 가구를 반영한 bank를 대조했다. Lite 3장면의 acoustic R@1m은 **+18.97~+36.25 pp**였다. 한 장면의 full protocol(36 headings)에서는 acoustic **+26.91 pp**, 예측 UnLoc 시각 점수와 융합한 R@1m **+8.68 pp** [6.32, 11.03]였다. 융합 비교에서는 시각 점수와 가중치를 고정했다. [Cycle 19 결과](results/furnished_bank_cycle19.json), [Cycle 20 출처 및 비교 조건](related_work.md#hssd-수치와-비교-조건), [UnLoc](https://arxiv.org/abs/2509.11301)

한 pilot 장면의 가구 표현·배치 ablation에서는 완전한 furnished bank의 acoustic 이득 중 true-height footprint box가 **7.8%**, 큰 가구 convex hull이 정확 배치에서 평균 **32.0%**, 수평축별 표준편차 10 cm의 배치 교란에서 평균 **29.5%**를 회복했다. 전체 가구 원본 mesh를 축별 표준편차 30 cm로 교란한 단일 실행의 회복률은 **10.1%**였다. 이 결과로 주석 정밀도에 대한 가설을 세울 수 있다. 장면 간 재현과 실제 주석 기반 성능은 후속 검증이 필요하다. [실험 조건·원본 경로와 전체 참고문헌](related_work.md)

## 억셉을 막는 핵심 문제

- **가장 가까운 선행연구와의 중복 위험 · Auris.** 누락 형상이 위치 추정을 왜곡한다는 설명과 실제 누락 물체를 넣는 상한 비교가 겹친다. Auris의 실측 Walk 2 종점은 **1.0 m 대 10.4 m**였고, 시뮬레이션 197개 층 전체의 평균은 **2.31 m 대 2.45 m**였다(p = 0.055). 논문은 자기 위치 검색, 가구 형상·배치 민감도, 동일 예측 vision을 고정한 fused R@1m 대조에 기여를 한정한다. 직접적인 성능 비교에는 공통 과제와 입력 조건이 필요하다. [Auris §4.4–4.5](https://arxiv.org/html/2612.02041v1#S4.SS4), [비교표](related_work.md#auris와-hssd-비교)

- 검증된 이득을 얻으려면 현재 테스트 시점에 실제 가구 형상이 필요하다. GT 가구 없이 단서를 복원하는 검증과 native stage 차이의 분리가 남았다. (`results/furnished_bank_cycle19.json`, `results/furnished_bank_full_cycle20.json`)
- 기존 test는 **3장면**이며 과거에 반복 사용됐다. Lite **19장면**은 GT-depth vision 보조 판정이다. 새 방법을 고정한 뒤 별도 평가에서 예측 vision으로 fused 효과를 확인해야 한다. (`results/test_eval_from_emb_three_encoders.json`, `results/lite_fused_eval_cycle13.json`)
- 시도한 fusion·encoder 학습 모듈은 주지표에서 재현할 개선을 보이지 않았다. 단서 제거, 무작위 단서, 고정 bank 대조로 새 모듈이 필요한지 검증한다.

## 지금 깊게 개발 중인 것

- **Cycle 26**은 furnished↔furnished 쌍으로 encoder를 재학습하고 furnished bank에서의 향상과 floorplan bank에서의 비용을 함께 비교한다. GPU 할당 대기 중이다.
- **Cycle 27**은 고정 colleague 임베딩에 주변 가구의 AABB 요약을 넣는 bank 보정을 검증했다. Oracle 기술자의 furnished 이득 평균 회복률은 **5.1%**, 장면별 acoustic 변화는 **+3.68 / -0.74 / -0.42 pt**로 **Kill**이다. (`results/oracle_descriptor_cycle27.json` · n1 작업 브랜치)

## 향후 방향과 대안

- **관측 조건부 bank**의 다음 후보는 RGB·depth에서 얻는 물체별 상대 위치와 표면 형상이다. 현재의 공간 집계 기술자를 RGB로 예측하는 투자는 보류한다. 더 풍부한 oracle 단서가 판정을 통과할 때 관측 기반 예측과 실제 vision 융합을 검증한다.
- **큰 가구 주석**은 한 장면의 furnished gain 약 **30%**를 회복했다. 실제 주석 비용과 다른 장면에서의 전이가 남았다. (`outputs/hssd_research/placement_replication_cycle24.json`)
- **렌더 확장**은 가구 포함 평면도 또는 3D scan을 테스트 입력으로 채택할 때 선택할 수 있다. Floorplan-only를 유지하면 위 twin gap을 닫는 메커니즘이 아직 필요하다.

## 주요 의사결정 근거

- **융합 규칙, Cycles 2–9·25 — 방법 실패.** Gate의 test 고정 융합 대비 **+0.27 pt** CI는 0을 포함했고, furnished 조건의 oracle weight 여유도 동료 기준 **+2.21 pt**였다. 평가한 규칙에는 추가 투자하지 않는다. (`results/fusion_rules_colleague.json`, `outputs/hssd_research/fusion_furnished_cycle25.json`)
- **Encoder·특징 보정, Cycles 12·13·15–17 — 방법 실패.** Twin loss의 재현 이득 **+1.04 pt**는 보조 acoustic 지표다. 최선의 특징 정합 **+2.00 pt** CI는 0을 포함했다. 같은 보정으로 격차를 닫는 방향은 보류한다. (`results/cycle13_seeds34_pairs.json`, `results/input_align_all116.json`)
- **Footprint boxes, Cycle 21b — 가설 실패.** 실제 footprint에서 true-height box가 회복한 비율은 **7.8%**였다. 큰 가구의 원래 mesh는 **55.0%**, 큰 hull은 반복 평균 약 **30%**를 회복했다. Cycles 22–24는 가구 표현의 정보량과 렌더·배치 realization이 모두 중요함을 보여준다. (`outputs/hssd_research/box_bank_cycle21b.json`, `outputs/hssd_research/fidelity_ladder_cycle22.json`, `outputs/hssd_research/placement_replication_cycle24.json`)
- **가구 요약 보정, Cycle 27 — 가설 실패.** 동결 teacher에 대한 학습 loss는 줄었고 기존 두 baseline을 모두 재현했다. 이 요약과 잔차 MLP 조합의 검색 이득은 장면 간에 재현되지 않았다. (`results/oracle_descriptor_cycle27.json` · n1 작업 브랜치)
- 실패는 구현·최적화·방법·가설·방향으로 구분한다. Baseline 재현과 학습 수렴을 확인한 뒤 방법이나 가설을 판단한다. 현재 근거는 후보 bank의 가구 정보에 대한 연구 방향을 지지한다.
