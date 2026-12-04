# av_localization_ju / HSSD — 사이클 15: 비대칭 두 타워(가구 질의 encoder ≠ 평면도 bank encoder) (2026-12-04 10:30 서버 시각, 사전등록)

## 병목 → 지금까지
가구 불일치 27 pt(사이클 10). 공유 타워에 twin 정합 항을 넣는 것(사이클 13)은 +1 pt. 가구 bank 오라클은 데이터 부재(Observed 렌더가 질의 pose 40개에만 있음)로 불가.

## 가설
질의(가구)와 bank(평면도)는 **다른 도메인**이므로 한 encoder가 둘을 같은 방식으로 읽어야 할 이유가 없다. bank 타워는 동료 encoder 그대로 두고(평면도 기하 표현 유지), **질의 타워만** 61k 쌍으로 적응시키면(대조 + twin 정합) 질의 임베딩이 "평면도 twin처럼" 바뀔 여지가 공유 타워보다 크다. 사이클 3의 사후 어댑터(동결 임베딩 위 소형)와 달리 질의 encoder 전체가 학습된다.

## arm (모두 동료 init, seed 0, 6 epoch, lr 1e-4, τ 0.1, λ 1; 사이클 13과 동일 배치)
- **query_only**: bank 타워 동결(=동료 임베딩 그대로, bank 캐시 재사용 가능), 질의 타워만 학습.
- **two**: 두 타워 모두 학습(초기값 동일, 가중치 비공유).
- 비교 기준: 사이클 13의 **공유 타워 twin arm**(lite acoustic 42.8, fused 52.7) 및 control(41.8/52.0), 동료(38.6/50.9).
- 음성 대조: query_only + 쌍 섞기(scene 내) → 붕괴해야 정상.
- 학습 검증: 손실·코사인 gap·drift 기록(기존 로그 형식).

## 사전등록 판정 (19 scene lite, 사이클 14 판정기; Δ는 공유 타워 twin arm 대비, scene-cluster CI)
- acoustic **≥ +2.0** 이고 CI가 0 배제 → Go(seed 추가 + val-3 full + fused 확인 후 test 1회).
- 0 ~ +2.0 또는 CI 0 포함 → Unknown(seed 1개 추가 후 재판정; 탐색 없음).
- ≤ 0 → Kill: "질의 encoder만 바꿔서는 가구 불일치를 못 넘는다" → 남는 것은 데이터(가구 포함 렌더) 측 결론.
