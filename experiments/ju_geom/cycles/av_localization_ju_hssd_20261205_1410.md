WIN: 0 | Cycle 28 한 뷰에서 가구 기술자 예측 사전등록 | src: outputs/hssd_research/furniture_descriptor_cycle28.json

# Cycle 28 · RGB와 depth40에서 Cycle 27 기술자 예측

Cycle 27에서 AABB 기술자 oracle은 평균 회복률 +5.1%로 기각됐다. 이번에는 별개로 그 기술자를 한 뷰에서 복원할 수 있는지 검증한다. 기존 SceneDescriptor를 재사용해 35차원 타깃을 만들며, frame_adapter_v4 metadata의 sample_index와 pose_xzyaw로 RGB와 depth40을 같은 뷰에 정렬한다. depth40은 이 데이터의 정렬된 GT depth proxy다. 결과는 이 입력 가용성을 전제로 한다.

116 train scenes에서만 표준화를 학습한다. 64×48 RGB용 3층 소형 CNN과 depth40 벡터를 합쳐 2층 MLP로 회귀한다. Adam 1e-3, batch 256, 12 epochs, seed 0·1·2, 최종 epoch 고정, GPU 시간은 seed당 최대 30분이다. 19 val scenes를 고정하고, 표본 누락이 있는 경우 사전 정의된 RGB/depth/pose 정합 검사에 따른 coverage를 집계한다. Test는 실행하지 않는다. CPU에서 공통 입력 캐시를 한 번 만든다.

주지표는 19개 val scene의 관측을 모아 기존 Cycle 27 기술자 각 차원별 R²를 계산한 뒤, 35개 차원과 3개 seed를 비가중 평균한 값이다. 상수 차원은 완전 예측이면 1, 그 외 0으로 기록한다. train 평균 예측과 depth40만 쓰는 ridge를 비교한다. 전체 평균 R² ≥0.40이면 **Go**로, 다음 단계는 예측한 d를 동일 위치·방향의 Cycle 27 g에 넣어 평가하는 것이다. R² <0.15이면 **Kill**, 그 사이는 **Pivot**이다. Go이고 주지표의 강한 baseline 대비 평균 향상이 seed 간 표본 SD보다 큰 경우 WIN 2, 그 외 Go는 WIN 1, Pivot·Kill 또는 미완료는 WIN 0이다.
