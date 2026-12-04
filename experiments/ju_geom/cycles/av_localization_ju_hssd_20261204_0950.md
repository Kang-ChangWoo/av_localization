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
