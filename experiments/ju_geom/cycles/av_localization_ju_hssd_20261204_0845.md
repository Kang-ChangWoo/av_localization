# av_localization_ju / HSSD — 사이클 13: twin 정합 손실로 encoder 미세조정 (2026-12-04 08:45 서버 시각, 사전등록)

## 병목 → 오라클 → 지금까지
사이클 10~12: 동료 116 scene encoder의 acoustic 오류 중 27 pt는 가구 불일치(twin 오라클), 초기 에너지+엔벨로프에 국소화, 동결 encoder 앞의 사후 입력 사상은 최대 +2.0(116 scene, 3/3 scene 양수, twin 무해, 용량-반응 있음)으로 기준 미달 Kill. 남은 길 = **encoder 자체를 쌍으로 재학습**.

## 가설
동료 encoder를 116 scene의 (가구 질의, 평면도 twin) 61,461쌍으로 미세조정할 때, **자기 twin과의 임베딩 코사인을 직접 당기는 항**(twin 정합)을 넣으면 넣지 않은 대조군보다 가구 질의의 acoustic R@1m이 오른다.

## 설계 (CPU, 쌍 특징 캐시 사용)
- 같은 초기값(동료 best.pt), 같은 seed·배치·lr(1e-4)·τ(0.1)·4 epoch. **유일한 차이 = 정합 항 λ(1−cos(q_i, twin_i)), λ=1.**
- 대조군(control): scene 내 softmax 대조 손실(질의 → 배치의 twin들; 0.5 m·15° 안은 양성 집합).
- 음성 대조: 대조군 자체가 동결(51.6)보다 크게 떨어지면 "미세조정이 해롭다"는 혼동 요인 → 그 경우 두 arm의 차이만 해석.
- 학습 검증: epoch별 con 손실, 코사인 gap(1−cos), param drift 기록.
- 평가: (1) val 3 scene 전체 프로토콜(36 heading, 6 물리 base; 특징 캐시 `emb_colleague_feats/val`), (2) **19 val scene lite**(엔벨로프 추가 캐시 `lite_val/*_env.npz`), scene-cluster CI. test는 Go일 때만 1회.

## 사전등록 판정 (twin arm − control arm, 같은 epoch 중 val-3 best)
- val-3 acoustic **≥ +4.5** 이고 **lite-19 Δ의 scene-cluster CI가 0을 배제** → Go: test 1회(fused w는 val 선택), seed 1개 추가.
- val-3 0~+4.5 또는 lite-19 CI가 0 포함 → Unknown: λ·epoch 탐색 없이, seed 1개만 추가해 재판정.
- ≤ 0 → Kill: "가구 불변성은 twin 쌍으로 직접 학습해도 안 생긴다" → 가구 불일치 극복은 데이터(가구 포함 평면도 렌더) 쪽 문제로 결론.
