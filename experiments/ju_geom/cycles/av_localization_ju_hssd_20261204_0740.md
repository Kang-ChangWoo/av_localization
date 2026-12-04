WIN: 1 | 하루 종합: 융합 규칙 Kill, 병목=가구 불일치 23~27 pt(오라클), 19 scene fused 판정기 구축; 등급 2 이상 성과 없음 | src: av_localization/experiments/ju_geom/results/twin_oracle_colleague.json
# HSSD 오디오-비전 융합 자율 연구: 2026-12-04 저녁 종합 보고 (창우님께)

작성: Claude(av_localization_ju 세션). 기준 코드: `/root/storage/implementation/shared_audio/av_localization_ju`, 보고서: `/root/research_guide/cycles/av_localization_ju_hssd_*.md`, 저장소: `av_localization/experiments/ju_geom` (브랜치 `ju/geom-acoustic`).
> 참고: 파일명의 시각(0740/0800/0830/0900)은 작성 순서 라벨이며 서버 시계보다 약 1시간 앞서 있다(실제 작성 06:50~08:30 서버 시각).

## 0. 한 줄 요약
(작성 시각 2026-12-04 07:40 서버 시각; 사이클 1~9 종합. H6 epoch 5~6과 seed-1 epoch 4는 참고용으로 완주 중이며 결론을 바꾸지 않는다.)
"고정 비율 융합을 adaptive하게 만들자"는 가설은 **9개 사이클, 3종류의 encoder 위에서 모두 기각**되었고, 성능을 움직인 유일한 요인은 **acoustic encoder가 본 scene 수**(12→116)였다. 그리고 그 효과는 **동료가 이미 학습해 둔 encoder에 들어 있다**(test fused 63.1→70.4). 내 fine-tune은 그것과 동등(−1.1 [−3.0,+0.8])이다.

## 1. 배운 것 (learned)
| 번호 | 사실 | 근거 |
|---|---|---|
| L1 | 파일럿 헤드라인 63.1은 약한 12 scene encoder 기준. 동료 116 scene encoder를 그대로 꽂으면 같은 고정 w 융합으로 **70.4** | test 1회, n=1472, Δ+7.3 [+5.4,+9.3] |
| L2 | acoustic 단독 24.5→40.9/43.1, 5 m 초과 "먼 혼동" 47%→31~33%. 융합 이득의 원천은 acoustic의 **장소 유일성**(먼 혼동 감소) | 세 encoder test 표 |
| L3 | adaptive 융합(query gate, candidate gate, FiLM 양방향, 가시영역 RIR 조건, 비선형 결합 규칙 6종)은 encoder가 약하든 강하든 고정 w와 같거나 나쁨 | 사이클 2~5, H7(−0.7~0.0), H8 |
| L4 | 상한(query별 신의 w)은 +14~16 pt로 크지만 **방향을 특징으로 예측 못 함**(57% vs 다수결 58%) → 닿을 수 없는 상한 | diagnose, headroom 재측정 |
| L5 | vision ray 재가중: 고정 encoder 위 +1.5~2.7 → 동료 encoder 위 +0.4(평균, 캐시 vision 기준 ≤0). acoustic이 강해지면 vision 재가중 여지도 사라짐 | stage3 recrays, H9 |
| L6 | 3 test scene은 Δ<4.5 pt를 판정할 수 없다. 19 val scene lite 판정기를 만들어 이 한계를 보완(최소 검출 Δ≈1.5) | lite_eval, scene-cluster CI |
| L7 | 학습 검증: FiLM zero-init(gamma·gain 모두 0)은 기울기 0 → 15 epoch 무학습. 이후 모든 학습 모듈에 param_drift 로그 | BUGGY_* 보관 |

## 2. 기각된 가설 (falsified)
- F1 고정 비율(1:1, 0.1:0.9)이 병목이다 → 기각. 1:1은 −10 pt로 나쁘지만, val에서 고른 고정 w를 어떤 학습·비학습 규칙도 못 넘음.
- F2 encoder 출력을 상대 모달리티 friendly하게 바꾸는 경량 어댑터(audio LowRank, 투영, 불변 사상) → 기각. 이동이 query마다 달라 사후 사상이 없음.
- F3 양방향 조건부 임베딩(v2a/a2v FiLM, 가시영역 RIR 조건) → 기각(학습 확인 후에도 0 ± 1).
- F4 "사이클 7의 +6.2는 새 학습 설계(다수 negative)의 기여" → 기각(Pivot). 동료 encoder와 동등.
- F5 밀집 negative 추가(H6) → 기각. val 정체 수준(48~50) 불변, 19 scene lite −1.0 [−2.6,+0.6].

## 3. 아직 모르는 것 (unknown)
- U1 (해소) vision ray 재가중은 70.4 위에서 +0.4 → 실질 0. 더 이상 unknown 아님.
- U2 (대부분 해소) seed 1은 seed 0을 epoch 1~3에서 ±1 pt 이내로 따라감 → 사이클 7 수치는 seed 요행이 아님. 4 epoch 완주 후 확정.
- U3 다른 데이터셋(Replica/MP3D) 전이 — 시작 안 함. DESDF 10 m vs GT 20 m 등 규약 불일치는 사용자 결정 필요.

## 4. 계속 투자할까? (invest?)
- **융합 모듈 자체: 중단 권고.** 세 encoder·9 사이클에서 일관되게 0. 논문 기여로 세우기 어렵다.
- **acoustic encoder의 장소 유일성(데이터·negative·scene 수): 계속.** 유일하게 숫자를 움직인 축. 다만 동료 레시피와 동등하므로, 다음 지렛대는 (a) scene 수 추가(116→전체 231 FP scene 중 RIR 확보분), (b) 평가 해상도(test scene 확대 — vision 캐시가 없어 acoustic-only lite로만 가능).
- **평가 인프라: 계속.** 3 scene test로는 어떤 융합 주장도 검증 불가. 19 scene lite는 acoustic-only이므로 vision 점수 캐시를 val 19 scene에 확장하면 fused도 판정 가능해짐(UnLoc test depth 부재 → recover_rays 방식 재사용 가능성 검토 필요).

## 5. 수치 표 (test 1회, w는 val 선택)
**5a. 세 encoder, 고정 w 융합 (test 1회, n=1472)**
| encoder | w(val) | fused R@1m | acoustic R@1m | 5 m 초과 오류 | Δfused vs 고정 [CI] |
|---|---|---|---|---|---|
| 고정 12 scene (파일럿) | .10 | 63.1 | 24.5 | 47.1 | — |
| 동료 full_scene_v1, 116 scene | .15 | **70.4** | 40.9 | 33.3 | +7.3 [+5.4,+9.3] |
| 내 fine-tune 116 scene ep5 | .05 | 69.4 | **43.1** | 31.3 | +6.2 [+4.2,+8.3] |
| 내 ep5 vs 동료 (paired) | | −1.1 [−3.0,+0.8] | +2.2 [−0.5,+4.9] | | 동등 |

**5b. 융합 쪽 변형 (모두 test 1회, Δ는 같은 encoder의 고정 w 대비)**
| 변형 | encoder | Δ test R@1m | 판정 |
|---|---|---|---|
| 1:1 고정 | 고정 / many116 / 동료 | −11.5 / −10.2 / −5.3 | 비율은 중요하지만 val 선택 고정 w로 충분 |
| 학습 query/candidate gate (3 seed) | 고정 | −0.5~+0.3 | Kill (사이클 2~5) |
| 학습 query/candidate gate (3 seed) | many116 | −0.7~0.0 | Kill (H7) |
| 양방향 FiLM(v2a, a2v), 가시영역 RIR 조건 | 고정 | 0 ± 1 (학습 확인 후) | Kill (사이클 4~5) |
| audio LowRank 어댑터 / 투영 / 불변 사상 | 고정 | ≤0 | Kill (사이클 3) |
| 비학습 결합 규칙 6종(min-max, 순위, RRF, top-K, 확률 곱, margin gate) | 고정 / 동료 | 최고 −0.2 / +0.3 [−0.2,+0.7]; 순위·곱은 −3~−21 | Kill (H8) |
| vision ray 재가중 (3 seed) | 고정 / 동료 | +1.5~2.7 / +0.7,+0.5,−0.1 | Kill (H9) |
| query별 신의 w (상한) | 고정 / many116 | +15.7 / +14.3 | 방향 예측 불가(57% vs 58%) |

**5c. encoder 학습 (val 3 scene acoustic R@1m, epoch 2~6 정체 구간)**
| run | 정체 수준 | 19 scene lite macro | 판정 |
|---|---|---|---|
| seed 0 (사이클 7) | 48~50.5 | 40.5 (동료 38.6, Δ+1.9 [+0.3,+3.5]) | 동료와 동등 |
| seed 1 | 47.9 / 48.7 / 50.0 (ep1~3) | — | seed 요행 아님 |
| H6 밀집 negative | 47.8~50.5 | 39.5 (Δ+0.9 [−0.7,+2.4]) | Kill |
| 8-way 대조군(neg7) | test fused 67.1 / acoustic 34.8 | — | 다수 negative가 8-way보다 낫다(+2.3 fused, +8.3 acoustic) |


## 6. 다음 사이클 후보의 실행 가능성 점검 (2026-12-04 06:00 서버 시각)
| 후보 | 상태 | 근거 |
|---|---|---|
| (a) acoustic 학습 scene 수 확대 | **막힘** | train 116 scene은 전부 사용 중. val 19는 선택용, test는 Observed RIR이 3 scene뿐(FP는 17). 더 넣을 scene이 없다. |
| (b) 19 val scene에 vision 점수 캐시를 만들어 fused lite 판정 | **GPU 필요** | 파일럿 vision ray는 다른 호스트의 frozen UnLoc 덤프(`/ssd1/...hssd_epoch020_evaluation_20261018/depth`)에서 왔고 이 호스트에는 없음. RGB 19/19, DESDF 19/19는 있음 → Depth-Anything-V2(ViT-L) + UnLoc epoch020을 ~1만 장에 다시 돌려야 함. 현재 8 GPU 모두 50%대 사용 중(2 h 유휴 카드 없음) → 오늘은 불가. |
| (c) 융합 규칙·gate·어댑터 추가 변형 | **중단 권고** | L3/L4/H7/H8. |
| (d) H9: vision ray 재가중을 70.4 위에서 재검 | **Kill** | +0.7 / +0.5 / −0.1 (3 seed), 캐시 vision 기준 ≤0 |

---
## 추가(사이클 10~12, 2026-12-04 오전 후반) — 가구 불일치가 진짜 병목이다
자세한 수치는 `_0800.md`, `_0830.md`, `_0900.md`.
1. **(사이클 10, Go)** 동료 116 scene encoder에서 질의 RIR을 같은 pose의 **평면도 twin**으로 바꾸면 acoustic 51.6→78.6(**+27.0 [+24.3, +29.8]**), 먼 혼동 25.9→9.4%, fused 81.2→90.3(+8.1). 고정 12 scene encoder의 gap(+29.0)과 거의 같다 → **scene 수 확대는 가구 불일치를 전혀 흡수하지 못했다.** 이것이 acoustic 오류의 절반이자, 사이클 2~9가 융합 쪽에서 한 번도 닿지 못한 크기다.
2. **(사이클 11, Pivot)** 불일치는 입력 특징 중 **에너지(초기 시간 구간)와 엔벨로프**에 있다(E+N을 twin으로 바꾸면 gap의 95% 회복; E 초기 절반만 51%, 후기 4%; 코히어런스는 7%로 거의 가구 불변).
3. **(사이클 12, Kill·신호)** 동결 encoder 앞의 사후 입력 정합: 전역 이동·특징 회귀는 −4~−8(불일치는 고정 편향이 아닌 query별 재분배). 임베딩 손실 사상만 6 scene −0.4 → **116 scene +2.0 [−0.1, +4.1], 3/3 scene 양수, twin 무해**. 기준(+4.5) 미달로 Kill이지만 용량-반응이 있는 유일한 방향.
4. **부수:** seed 1 best 51.9(val) / lite-19 41.2(+0.7 [−0.5,+1.8]); H6 밀집 negative best lite-19 41.4(+1.0 [−0.2,+2.1]) → 세 fine-tune 모두 동등, H6 Kill 확정.

### 투자 권고 갱신
- 융합 규칙·gate·어댑터: 중단(변경 없음).
- **acoustic 가구 불변성이 다음 지렛대**이며, 방법은 사후 사상이 아니라 **encoder 재학습 + twin 쌍 정합 손실**(GPU 1장, run당 ~1 h). 판정 기준을 미리 둔다: val acoustic 51.6 → ≥ +4.5 이고 lite-19에서 scene-cluster CI가 0을 배제하면 Go, test 1회.
- 평가 해상도(19 val scene vision 캐시)는 여전히 GPU 대기.

---
## 추가 2 (사이클 13~15 + 19 scene fused 판정기, 2026-12-04 11:15 서버 시각)
자세한 수치: `_0845.md`(13), `_0950.md`(14), `_1030.md`(15).
1. **(사이클 14, 인프라)** 19 val scene에서 **fused**를 scene-cluster CI로 판정할 수 있는 판정기를 만들었다. vision은 GT depth(frame_adapter_v4) 기반 ray 점수(예측 ray보다 +7.8 pt 낙관, 상대 비교용), heading 6개. pilot 3 scene에서 full 프로토콜과 소수점까지 일치 확인. 동료 encoder: acoustic 38.6 / fused 50.9. 이 판정기의 최소 검출 Δ는 약 0.5~1 pt(scene CI)로, test 3 scene(4.5 pt)보다 5배 이상 민감하다.
2. **(사이클 13, 기준 미달)** 동료 encoder를 61k (가구 질의, 평면도 twin) 쌍으로 미세조정하며 twin 정합 항을 넣으면, 같은 조건의 대조군보다 acoustic **+0.8~1.0**(3 seed 모두, CI 0 배제), fused +0.3~0.7. 실재하지만 27 pt gap의 1/30 → 주 기여 아님. 부수: 쌍 데이터로 미세조정하는 것 자체가 +3.2 acoustic / +1.1 fused(동료 대비); 무작위 초기화 12 epoch(GPU 2분)로 동료 수준 재현.
3. **(사이클 15, Kill)** 비대칭 타워(질의 encoder만 적응 −2.1, 두 타워 분리 −2.7)는 공유 타워보다 유의하게 나쁨. 질의·bank가 같은 기하 표현을 공유해야 일반화된다.

### 종합 결론 (오늘 15 사이클)
- 융합 규칙(사이클 2~9): 고정 선형 합이 한계가 아님 — **Kill**.
- acoustic encoder(사이클 6~7, 13, 15): scene 수가 유일한 큰 지렛대였고 동료가 이미 확보; 쌍 미세조정 +3, 정합 항 +1은 "공짜 소폭"; 구조 변형은 해로움.
- **진짜 병목 = 가구 불일치 27 pt(acoustic) / 8 pt(fused)**, 초기 에너지+엔벨로프에 국소화. encoder 쪽 어떤 변형으로도 1~2 pt 이상 못 줄임 → **데이터 측 결론**: bank를 평면도만으로 렌더하는 전제 자체가 비용. 다음 선택은 창우의 결정 사항: (a) 가구 포함(또는 가구 분포 샘플링) bank 렌더 — 렌더러·시간 필요, (b) 가구에 덜 민감한 입력 특징 설계(코히어런스는 이미 불변이나 정보가 적음; 초기 에너지의 가구 민감 성분 분리), (c) 평가 해상도: 19 scene fused 판정기를 앞으로의 기준으로 채택.
- GPU: 오늘 encoder 실험은 전부 CPU/GPU 수 분 규모라 n1 카드를 거의 쓰지 않았고 반납했다. UnLoc 예측 depth 재추론은 모델 코드가 이 호스트에 없어 보류.

---
## 추가 3 (사이클 16, 2026-12-04 12:30 서버 시각) — 특징 설계로도 불가, encoder 쪽 종료
가구 민감 입력 성분(초기 에너지, 엔벨로프, 에너지 전부)을 제거하고 처음부터 학습해도 twin gap은 23.4 → 24.5~25.5로 **줄지 않고**, 관측 acoustic만 −3~−9 pt 떨어진다. 가구 민감 성분이 곧 장소 정보 성분이다. 자세한 표는 `_1120.md`.

## 오늘의 결론 한 줄 (창우님께)
HSSD 융합 연구의 병목은 **융합 규칙도, encoder 설계도 아니고, 평면도만으로 렌더한 bank와 가구 있는 실제 소리 사이의 23~27 pt 도메인 차이**입니다. 오늘 16 사이클 중 이것을 encoder·특징·융합 쪽에서 줄이려는 모든 시도는 ≤ +1 pt였고, 유일하게 큰 숫자를 움직인 것은 scene 수(동료가 이미 확보)였습니다. 다음 투자는 데이터(가구 포함 bank 렌더 / 가구 증강) 쪽이며, 그 판정에는 오늘 만든 19 scene fused 판정기(최소 검출 Δ ≈ 0.5~1 pt)를 쓰시면 됩니다.

### 오늘의 사이클 파일 (모두 `/root/research_guide/cycles/`, 저장소 `av_localization/experiments/ju_geom/cycles/`에 미러)
- `av_localization_ju_hssd_20261203_{1745,1900,2130,2330}.md`, `..._20261204_0130.md` — 사이클 1~9 (융합 규칙·gate·어댑터·encoder scene 수·동료 기준선·H6~H9)
- `..._20261204_0740.md` — 저녁 종합(이 파일) + 추가 1~3
- `..._0800.md` 사이클 10 twin 오라클 / `..._0830.md` 11 특징 분해 / `..._0845.md` 13 twin 정합 손실 / `..._0900.md` 12 입력 정합 / `..._0950.md` 14 19-scene fused 판정기 / `..._1030.md` 15 비대칭 타워 / `..._1120.md` 16 성분 제거
- 코드·결과: `av_localization/experiments/ju_geom/{hssd_research_snapshot,results}` (브랜치 `ju/geom-acoustic`)

---
## 추가 4 (사이클 17, 2026-12-04 13:10 서버 시각) — 렌더 없는 데이터 측 근사도 Kill
61k 쌍에서 얻은 가구 섭동(관측 − twin)을 bank 도메인 특징에 옮겨 붙이는 증강은 대조군 대비 acoustic −0.9 / −1.2 / +0.0, fused −0.5 / 0.0 / −0.6 (19 scene CI). 가구 섭동은 위치·배치 특수적이어서 전이되지 않는다. 자세한 표 `_1240.md`.
**오늘의 최종 상태(17 사이클)**: 융합 규칙·encoder 손실·구조·특징 설계·특징 공간 증강 모두 Kill 또는 ≤ +1. 남은 지렛대는 (1) 가구 포함 bank 렌더(렌더러 필요), (2) 19 scene fused 판정기를 표준 평가로 채택. 등급 2 이상 성과는 없었고, 등급 1은 오라클·진짜 기준선·판정기였다.
