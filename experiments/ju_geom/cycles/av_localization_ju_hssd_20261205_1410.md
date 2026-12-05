WIN: 0 | Cycle 28 Kill (3/3 seed 평가) | mean R² -0.0108 | src: outputs/hssd_research/furniture_descriptor_cycle28.json

# Cycle 28 · RGB와 depth40에서 Cycle 27 기술자 예측

Cycle 27에서 AABB 기술자 oracle은 평균 회복률 +5.1%로 기각됐다. 이번에는 별개로 그 기술자를 한 뷰에서 복원할 수 있는지 검증한다. 기존 SceneDescriptor를 재사용해 35차원 타깃을 만들며, frame_adapter_v4 metadata의 sample_index와 pose_xzyaw로 RGB와 depth40을 같은 뷰에 정렬한다. depth40은 이 데이터의 정렬된 GT depth proxy다. 결과는 이 입력 가용성을 전제로 한다.

116 train scenes에서만 표준화를 학습한다. 64×48 RGB용 3층 소형 CNN과 depth40 벡터를 합쳐 2층 MLP로 회귀한다. Adam 1e-3, batch 256, 12 epochs, seed 0·1·2, 최종 epoch 고정, GPU 시간은 seed당 최대 30분이다. 19 val scenes를 고정하고, 표본 누락이 있는 경우 사전 정의된 RGB/depth/pose 정합 검사에 따른 coverage를 집계한다. Test는 실행하지 않는다. CPU에서 공통 입력 캐시를 한 번 만든다.

주지표는 19개 val scene의 관측을 모아 기존 Cycle 27 기술자 각 차원별 R²를 계산한 뒤, 35개 차원과 3개 seed를 비가중 평균한 값이다. 상수 차원은 완전 예측이면 1, 그 외 0으로 기록한다. train 평균 예측과 depth40만 쓰는 ridge를 비교한다. 전체 평균 R² ≥0.40이면 **Go**로, 다음 단계는 예측한 d를 동일 위치·방향의 Cycle 27 g에 넣어 평가하는 것이다. R² <0.15이면 **Kill**, 그 사이는 **Pivot**이다. Go이고 주지표의 강한 baseline 대비 평균 향상이 seed 간 표본 SD보다 큰 경우 WIN 2, 그 외 Go는 WIN 1, Pivot·Kill 또는 미완료는 WIN 0이다.

## 캠페인 평가 결과

| Seed | Mean R² | Train-mean R² | Depth ridge R² |
|---|---:|---:|---:|
| 0 | -0.0152 | -0.0174 | -0.0079 |
| 1 | -0.0162 | -0.0174 | -0.0079 |
| 2 | -0.0011 | -0.0174 | -0.0079 |

| Dimension | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| bed_count_1.5m | 0.0777 | 0.1033 | 0.0682 |
| bed_area_1.5m | 0.0902 | 0.1212 | 0.0833 |
| bed_mean_height_1.5m | 0.0870 | 0.1124 | 0.0756 |
| sofa_count_1.5m | 0.0341 | 0.0320 | 0.0316 |
| sofa_area_1.5m | 0.0576 | 0.0555 | 0.0707 |
| sofa_mean_height_1.5m | 0.0448 | 0.0424 | 0.0559 |
| table_count_1.5m | -0.1778 | -0.2380 | -0.0977 |
| table_area_1.5m | -0.0781 | -0.0718 | -0.0612 |
| table_mean_height_1.5m | 0.0029 | 0.0001 | 0.0027 |
| cabinet_count_1.5m | -0.0974 | -0.1947 | -0.0555 |
| cabinet_area_1.5m | -0.0330 | -0.0072 | 0.0085 |
| cabinet_mean_height_1.5m | 0.0167 | 0.0329 | 0.0312 |
| other_count_1.5m | 0.0698 | 0.0585 | 0.0680 |
| other_area_1.5m | -0.0600 | -0.0386 | -0.0568 |
| other_mean_height_1.5m | -0.0311 | 0.0008 | -0.0466 |
| bed_count_3.0m | 0.0034 | 0.0481 | 0.0073 |
| bed_area_3.0m | 0.0462 | 0.0881 | 0.0455 |
| bed_mean_height_3.0m | 0.0428 | 0.0788 | 0.0372 |
| sofa_count_3.0m | 0.0028 | 0.0118 | 0.0024 |
| sofa_area_3.0m | 0.0631 | 0.0622 | 0.0809 |
| sofa_mean_height_3.0m | 0.0168 | 0.0196 | 0.0291 |
| table_count_3.0m | -0.4508 | -0.5834 | -0.3121 |
| table_area_3.0m | -0.0956 | -0.0935 | -0.0771 |
| table_mean_height_3.0m | 0.0005 | 0.0047 | 0.0064 |
| cabinet_count_3.0m | -0.3157 | -0.5104 | -0.2599 |
| cabinet_area_3.0m | -0.1060 | -0.0993 | -0.0570 |
| cabinet_mean_height_3.0m | -0.0256 | -0.0148 | -0.0155 |
| other_count_3.0m | 0.0013 | 0.0052 | -0.0089 |
| other_area_3.0m | -0.0737 | -0.0335 | -0.0671 |
| other_mean_height_3.0m | -0.0781 | -0.0130 | -0.0515 |
| nearest_distance | 0.0809 | 0.0999 | 0.1009 |
| nearest_bearing_sin | 0.0390 | 0.0312 | 0.0319 |
| nearest_bearing_cos | 0.0701 | 0.0560 | 0.0665 |
| free_floor_1.5m | 0.1272 | 0.1367 | 0.1208 |
| free_floor_3.0m | 0.1174 | 0.1281 | 0.1048 |

판정은 **Kill / WIN 0**이다. 세 seed와 19개 val 장면을 평가했다. 이 결과의 depth40은 정렬된 GT proxy다.
