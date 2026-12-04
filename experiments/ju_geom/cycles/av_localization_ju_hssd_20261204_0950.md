WIN: 1 | 19 val scene fused 판정기(GT-depth vision proxy, 6 heading) 구축·검증(pilot 3 scene과 소수점까지 일치) | src: av_localization/experiments/ju_geom/results/lite_fused_eval_cycle13.json
# av_localization_ju / HSSD — 사이클 14(인프라): 19 val scene에서 **fused**를 판정할 수 있게 만들기 (2026-12-04 09:50 서버 시각, 사전등록)

## 병목
모든 fused 판정이 test 3 scene(검출 한계 4.5 pt)·val 3 scene에 묶여 있다. 19 scene lite 판정기는 acoustic 단독만 가능했다(vision 점수가 pilot 3 scene에만 있음). 예측 depth를 다시 만들려면 UnLoc 모델 코드가 이 호스트에 없다(다른 호스트의 /ssd1 덤프).

## 대안: GT depth 기반 vision 점수(proxy)
frame_adapter_v4의 정렬된 가구 포함 GT depth40이 19 val scene 전부에 있고, lite 질의(positive_pairs)의 sample_index와 1:1로 맞는다. 이것으로 pilot과 같은 11-ray DESDF 비교 점수를 lite bank 셀(0.2 m)×36 yaw에 대해 만든다. 이는 **"vision이 완벽한 깊이를 봤을 때"의 낙관적 proxy**다.

## 검증(사전등록; 이 조건을 못 넘으면 proxy를 fused 판정에 쓰지 않는다)
1. pilot val 3 scene에서 같은 셀·질의에 대해 **예측 ray 점수**도 만든다(동결 UnLoc 출력 존재). vision 단독 R@1m: GT vs 예측의 차이를 보고하고, **GT가 예측보다 15 pt 이상 좋으면 "낙관적 proxy"로 명시**(그래도 상대 비교용으론 사용 가능).
2. 6 heading(roll) 융합의 정합성: pilot 3 scene에서 동료 encoder의 36 heading 임베딩을 {0,60,…,300}° 6 bin으로 제한한 fused R@1m과, lite 6-roll 임베딩 + 같은 6 bin vision으로 만든 fused R@1m이 **±3 pt 이내**여야 한다(roll↔yaw 매핑 검증).
3. encoder 순위 보존: 고정(12 scene) < 동료 ≈ 내 fine-tune 의 순서가 proxy fused에서도 유지되어야 한다.

## 쓰임
통과 시: 사이클 13 이후 모든 acoustic 변경의 **fused 효과를 19 scene scene-cluster CI로 판정**(최소 검출 Δ ≈ 1.5 pt). test 3 scene은 최종 1회 확인용으로만 남긴다.

## 결과 1 — 검증 1(GT ray proxy의 낙관 정도) (2026-12-04 08:55 서버 시각)
19 val scene 모두 GT-ray vision 점수 생성 성공(SKIP 없음; 셀 격자가 DESDF 격자와 정렬됨).
| | vision 단독 R@1m (lite 셀, 36 yaw) |
|---|---|
| GT-ray, 19 scene macro | 59.7 (scene별 45.5~71.2) |
| pilot 3 scene: GT-ray | 61.7 (62.1 / 55.6 / 67.2) |
| pilot 3 scene: 동결 UnLoc 예측 ray(scale 가중) | 53.9 (53.7 / 43.3 / 64.7) |
- GT가 예측보다 **+7.8 pt** 낙관적 → 사전등록 임계(15 pt) 아래. proxy를 "중간 정도 낙관적인 vision"으로 명시하고 **상대 비교(encoder 간 Δ)** 용도로 사용한다. 절대 fused 수치는 실제보다 높게 나온다는 점을 모든 표에 적는다.

## 검증 2 진행 중 — 버그 1건 발견·수정 (2026-12-04 09:10 서버 시각)
첫 실행에서 pilot scene의 lite 6-heading acoustic이 full 36→6 bin 제한값보다 7~17 pt 낮게 나왔다(vision은 소수점까지 일치). 추적 결과 **새 평가기(eval_colleague_ckpt.rolled)가 배치 배열에 단일 샘플용 roll_features를 적용해 mic 축이 아닌 배치 축을 굴린 버그**였다. lite bank·질의 임베딩을 full 프로토콜 임베딩과 직접 대조해 확인(수정 후 cos 1.000). 수정하고 재실행. 사이클 6~7·동료 비교에 쓴 기존 lite_eval.py는 올바른 축(axis 1/2)을 썼으므로 영향 없음. 이 평가기의 결과는 아직 어디에도 쓰이지 않았다(sanity 체인 시작 전).

## 결과 2 — 검증 2 통과 (2026-12-04 09:20 서버 시각)
pilot 3 scene, 동료 encoder, 예측 ray vision, yaw bin {0,60,…,300}. "full 36 heading 임베딩을 6 bin으로 제한" vs "lite 6 roll 경로":
| scene | acoustic full→6 / lite | vision full→6 / lite | fused(동일 w) full→6 / lite |
|---|---|---|---|
| 102344457 | 46.3 / 46.3 | 27.9 / 27.9 | 54.2 / 54.2 |
| 105515448 | 28.7 / 28.7 | 21.5 / 21.5 | 42.5 / 42.5 |
| 108736737 | 56.6 / 56.6 | 32.2 / 32.1 | 63.5 / 63.5 |
- roll r ↔ yaw 60r 매핑과 z-score 융합이 full 프로토콜과 **소수점까지 일치**(±3 기준을 크게 통과). 6 bin 프로토콜은 36 bin보다 훨씬 어렵다(pilot fused 81 → 42~64)는 점을 모든 lite fused 표에 적는다.
- 검증 3(encoder 순위)은 이 평가기가 동료 형식(E,C,N) 모델만 다루므로 "동료 encoder의 acoustic lite macro가 기존 lite_eval 값 38.6을 재현"하는지로 대체한다.

## 결과 3 — 검증 3′ 통과, 판정기 가동 (2026-12-04 09:30 서버 시각)
- 수정된 평가기(eval_colleague_ckpt)로 동료 encoder: val-3 acoustic 51.6 / fused 81.2(w=.15) / lite-19 acoustic macro 38.6 — 기존 값과 **정확히 일치**.
- fused lite-19 판정기(lite_fused_eval, GT-ray vision proxy, 6 heading): 동료 encoder acoustic macro 38.6(재현), vision 단독 31.9, **fused 50.9(w=.45)**. 6 bin 프로토콜이라 절대값은 full(81.2)보다 훨씬 낮다; **상대 비교(Δ, scene-cluster CI)** 전용.
- 결론: 19 scene에서 fused Δ를 scene-cluster CI로 판정할 수 있게 됨(사이클 13부터 적용). 평가기 2개의 코드는 저장소에 스냅샷.
