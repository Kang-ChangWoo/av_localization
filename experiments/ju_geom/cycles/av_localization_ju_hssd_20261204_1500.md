WIN: 1 | Cycle 18 furnished bank +18.97 pt, Go | src: av_localization/experiments/ju_geom/results/furnished_bank_cycle18.json
# Cycle 18 · Furnished bank oracle

## 가설과 고정 설계

가구를 넣은 bank가 가구가 있는 관측 질의의 23–27 pt twin gap 대부분을 회복한다. 동일한 좌표와 encoder에서 floorplan bank를 furnished bank로 한 번 교체한다. Pilot val 세 scene의 lite bank 셀 수는 3,961 / 4,017 / 6,385다. 가장 작은 `108736737_177263406`을 고정한다. Pilot schedule과 lite NPZ의 XYZ 및 순서는 같은 3,961개다. 모든 셀의 고정 XYZ에서 base-000 여섯 채널 RIR 하나씩 렌더한다. 평가 시 채널 roll로 60° 간격 6개 heading을 만든다(`hssd_research/lite_val_bank.py:5`, `hssd_research/eval_colleague_ckpt.py:54`). 렌더 유효성에 따라 grid를 다시 고르지 않는다. 3,961개가 모두 검증되지 않으면 실행 미완료로 기록한다.

## 가구 형상과 생산 실행 경로

- `RIR/manifests/rir_catalog_v1.json:34`의 공식 Observed와 `:49`의 `clutter_100`은 과거 다른 scene의 선례다. 선택한 val scene은 `RIR/manifests/positive_pairs_v1/schedules/val/108736737_177263406.json:43`과 `RIR/Observed/val/108736737_177263406/records/p00028/base_acoustic_yaw_000.json:3`, `:33`으로 확인했다. Observed receipt의 형상 SHA-256과 실제 furnished `source/hssd-hab/scenes/108736737_177263406.scene_instance.json`의 SHA-256이 일치한다(`916cfc6754a8e7db3d14159fcf060bd4240555fcce9a29b4a7b4c60673bceed8`).
- `RIR/Geometry/108736737_177263406/furnished.scene_dataset_config.json`은 원래 stage GLB와 가구 템플릿을 가리킨다. 생산 함수로 registry를 임시 경로에 재구성해 동일한 resolved asset 참조와 386개 object instance를 확인했다(`RIR/tools/positive_pairs_v1/hssd_positive_pairs.py:146`). 같은 파일 `:325`, `:352`의 생산 Observed worker를 사용한다. Worker는 source와 array의 XYZ를 유지하고 asset 로드 뒤 object count를 검증한다.
- Worker 8개에 각 acoustic threads 2개를 배정하고 64 poses마다 독립 프로세스를 맡긴다. 생산 launcher는 최대 38 workers / 76 CPU slots를 지원한다(`RIR/tools/positive_pairs_v1/launch_node2_positive_pairs.py:14`). 생산 supervisor는 두 CPU 슬롯을 한 worker에 배정하고 검증을 마친 record만 집계한다(`RIR/tools/positive_pairs_v1/hssd_rir_supervisor.py:130`, `:142`, `:162`). Supervisor의 일부 상위 작업 영수증은 `split=train`을 고정 표기한다(`:84`). 이 실행의 schedule, worker record 및 평가 경로는 모두 `val`이다.
- Render 예산은 `clutter_100` shard manifests의 약 5.5 s / 6-channel array에 근거한 약 6.1 CPU-worker-hours다. 8개 worker에서 이상적 약 45분, simulator 시작과 I/O를 포함해 약 50–65분으로 예상한다. 현재 scene의 기존 Observed 340개 array 크기로 추정한 raw 약 3.05 GB(관측 최대 크기 기준 3.34 GB), f16 bank features 약 0.10 GB, 작업용 4 GB를 잡는다.
- 출력은 `outputs/hssd_research/furnished_bank/108736737_177263406/` 아래 전용 root에 저장한다. 이 경로의 bank는 native stage와 가구를 함께 포함하고 현재 floorplan bank는 래스터 기반 extrusion이다. 따라서 이 비교는 운영상의 도메인 일치 상한이며 가구만의 효과를 분리하려면 후속 native stage-only 대조가 필요하다.

## 판정

동료 encoder를 주판정, `twin_s0_ep4`를 보조판정으로 고정한다. 같은 680개 val query ID와 bank 셀에서 acoustic R@1m을 계산한다.

| 조건 | 질의 | Bank |
|---|---|---|
| (a) | 가구 있는 Observed | 기존 floorplan |
| (b) | 가구 있는 Observed | 새 furnished |
| (c) ceiling | floorplan twin | 기존 floorplan |
| (d) 음성 대조 | floorplan twin | 새 furnished |

주효과는 (b)−(a)이며 같은 질의의 성공 여부 차이를 10,000회 paired query bootstrap(seed 0)하여 95% CI를 구한다. (c)−(a) 대비 회복 비율을 함께 보고한다. 음성 대조의 사전 예측은 mismatch가 역전되어 (d)−(c) < 0인 것이다. 두 encoder 모두 점추정과 CI를 기록한다.

- **Go**는 동료 encoder의 (b)−(a) ≥ +10.0 pt이며 CI 하한 > 0이다. Changwoo에게 추가 val scene 2개와 fused 평가를 요청한다.
- **Unknown**은 양수이나 +10.0 pt 미만이거나 CI가 0을 포함하는 경우다.
- **Kill**은 (b)−(a) ≤ 0이다.

## 실행

프로젝트 루트에서 dry-run으로 경로와 Habitat-Sim 0.2.2 AudioSensorSpec import를 확인했다. Native simulator 실행은 Changwoo 승인 이후 진행한다.

```bash
/opt/conda/envs/shared_audio/bin/python hssd_research/render_furnished_bank.py --dry-run --workers 8
/opt/conda/envs/shared_audio/bin/python hssd_research/render_furnished_bank.py --execute --workers 8
/opt/conda/envs/shared_audio/bin/python hssd_research/furnished_bank_eval.py
```

## 관측 결과

| Encoder | (a) % | (b) % | (c) % | (d) % | Δ observed pt [95% CI] | Δ reverse pt [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| colleague | 56.62 | 75.59 | 71.03 | 56.47 | +18.97 [+15.00, +23.09] | -14.56 [-18.68, -10.59] |
| twin_s0_ep4 | 57.06 | 76.91 | 71.03 | 56.03 | +19.85 [+15.88, +23.82] | -15.00 [-18.97, -10.88] |

- 배운 점은 3,961개 셀과 680개 동일 질의에서 동료 encoder의 (b)−(a)가 **+18.97 pt**, 95% paired query CI **[+15.00, +23.09] pt**, (c)−(a) 대비 회복 비율 **131.6%**라는 점이다.
- 관측 질의의 가구 일치 bank 가설에 사전등록 기준을 적용한 결과는 **Go**이다.
- 음성 대조의 관측치는 (d)−(c) **-14.56 pt**다. 사전 예측은 음수였다.
- 남은 불확실성은 scene 간 재현성과 canonical extrusion을 native stage로 바꾼 효과다.
- 투자 판정은 **Go**이다. Changwoo에게 추가 val scene 2개와 fused 평가를 요청한다.
