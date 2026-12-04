WIN: 1 | HSSD 평가 코드 감사 및 기존 수치 재검증, Cycle 19 Go / WIN 1 | src: av_localization/experiments/ju_geom/results/audit_20261205_0500.txt
# HSSD 코드 감사 · 2026-12-05 05:00 KST

## 감사 범위

`hssd_research/*.py`와 Git snapshot을 확인했다. `lab-gpu-board`를 갱신한 뒤에도 이 프로젝트의 독립 감사 파일은 발견하지 못했다. 답변 및 감사 요약은 `/root/lab-gpu-board/reviews/av_localization_discussion.md`에 기록했다.

## 확인 사항과 수정

| 경로 | 문제 및 재검증 결과 |
|---|---|
| `test_eval_from_emb.py`, `common.py` | 문서의 scene-cluster CI와 실제 query bootstrap이 달랐다. 저장된 scene별 성공률 및 전체 1,472건과 일치하는 scene별 건수(552, 488, 432)로 paired scene bootstrap을 다시 계산했다. 116-scene 자체 모델 대 동료 모델의 fused Δ는 **−1.09 pt**, CI는 **[−2.46, 0.00] pt**다. 기존 [−2.99, +0.82]는 query bootstrap이었다. 점추정은 그대로다. 세 scene으로 통계적 동등성은 검증하지 않았다. |
| `test_eval_from_emb.py`, `test_eval_encoder.py`, `fusion_rules.py`, `stage1_fusion.py` | 실제 선택은 val에서 이루어졌다. 초기 Stage 1은 전체 test weight curve도 공개했고 이후 비교 여러 건이 동일한 세 test scene을 다시 사용했다. 이 수치는 하나의 재사용된 holdout에서 나온 탐색적 근거다. 앞으로 명시적 test 실행을 요구하며 Stage 1과 gate는 val에서 정한 설정만 test에 적용한다. Test 결과 재저장을 거부한다. 이번 감사는 보존된 집계만 사용했다. |
| `lite_eval.py`, `lite_fused_eval.py`, `eval_colleague_ckpt.py`, `pairwise_lite.py` | Lite acoustic 경로의 invalid query 포함과 invalid nearest-cell rank, lite-19 일부 scene의 묵시적 누락, 두 파일 비교 시 scene 교집합으로 축소하는 동작을 수정했다. 19개 val cache 모두 valid query와 valid nearest cell을 가졌다. 680-query scene의 acoustic R@1m **55.88%**, median rank **7** 및 colleague fused 21개 weight의 hit grid가 기존 결과와 정확히 일치했다. |
| `eval_colleague_ckpt.py`, `colleague_encoder_eval.py`, `colleague_test_bank.py` | 전역 checkpoint mask를 encoder별로 바꿨다. 기존 `:bank` fallback이 query mask를 덮어쓸 수 있었고 test embedding export는 mask를 생략했다. 모의 encoder에서 masked query와 원본 bank를 연달아 불러 재현했다. 기존 공개된 단일 tower mask 평가와 unmasked 다중 tower에는 영향이 없다. 여섯 roll에서 배치 축과 단일 샘플 축이 일치하는 검사, 누락/중첩 bank shard 검사도 추가했다. |
| `input_align.py`, `finetune_twin_align.py`, `train_encoder_scaled.py` | 입력 정합의 임의 split 지정과 train feature 디렉터리에 섞인 외부 scene을 차단했다. 정합 평가는 누락 행이 있으면 위치와 yaw로 score-cache truth에 대응한다. 기존 3개 pilot val scene의 순서는 544/480/680행 전부 일치했다. 쌍 섞기 대조는 두 손실의 대응을 함께 끊는 기존 설계를 유지했다. |
| `stage3_adapt.py`, `stage4_bidir.py` | Stage 3은 모듈 생성 뒤 시드를 지정했다. Stage 4 shuffle은 test 장면의 permutation을 모듈 생성 전 공용 RNG에서 뽑았다. 모듈 초기화를 직접 seed하고 split별 permutation RNG를 분리했다. CPU 검사에서 같은 시드의 초기값 일치와 공용 RNG 독립성을 확인했다. 기존 stage 학습은 재실행하지 않아 보정된 R@1m은 미확인이다. |
| `furnished_bank_eval.py`, `render_furnished_bank.py`, `furnished_bank_cycle19.py` | 렌더 receipt와 scene/split/음향 설정/배열 계약을 교차 확인한다. Snapshot에서 실제 Habitat-Sim 0.2.2 dry-run을 실행했고, 세 scene의 첫/마지막 렌더 receipt와 배열 checksum을 확인했다. 기존 두 cycle의 중복 scene acoustic Δ가 일치했다. Cycle 19의 결과는 acoustic +18.97/+23.90/+36.25 pt, fused macro **+16.13 pt**, 음성 대조 전부 음수로 **Go**다. 기존 자동 등급은 세 scene을 세 학습 시드처럼 셌으므로 **WIN 1**로 고쳤다. |
| Snapshot 경로 | 복제 위치에서 `workspace/hssd_root` 상대 경로가 틀렸다. 프로젝트 위치를 공통으로 해석하며 동기화에서 누락된 `dump_embeddings_encoder.py`와 `HSSD_EMB_DIR`도 복구했다. |

판정 기준과 기존 결과 JSON은 보존했다. 이 감사로 새 test 평가나 새 GPU 학습을 수행하지 않았다. 단위 회귀 테스트는 `experiments/ju_geom/tests/test_audit.py`다.
