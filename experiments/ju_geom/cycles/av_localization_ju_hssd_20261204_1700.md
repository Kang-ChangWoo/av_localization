WIN: 2 | 3 scene × 6 encoder seed 재현; test-time floorplan에 가구가 필요한 oracle | src: av_localization/experiments/ju_geom/results/furnished_bank_cycle19.json
# Cycle 19 · Furnished bank oracle 재현

가구를 넣은 bank가 Cycle 18의 acoustic 이득을 다른 두 pilot val scene에서도 재현하고 GT-depth vision과의 융합에서도 이득을 낸다는 가설을 등록한다. 기존 `108736737_177263406`의 3,961개 RIR를 재사용한다. `102344457`의 4,017개와 `105515448_173104512`의 6,385개 lite bank 셀에서 base-000 RIR 하나씩 렌더한다. 나머지 다섯 heading은 동일한 channel roll로 만든다. 각 scene의 원래 Observed 가구 형상, 기존 셀 좌표와 query 순서를 유지한다. 두 scene은 CPU worker 8개, nice 10으로 순차 실행한다. 결과는 `outputs/hssd_research/furnished_bank/<scene>/`에 저장한다. Cycle 18의 생산 로그 `outputs/hssd_research/furnished_bank/108736737_177263406/run/status.json`에 기록된 3,961개 / 2,372.17초를 적용하면 약 40분과 64분, 합계 약 104분이다. 이 추정은 렌더에 해당하며 CPU 평가는 이후 진행한다.

동결 동료 encoder를 주판정으로 고정하고 `twin_s0_ep4`에서 동일 비교를 보조 보고한다. 세 scene에서 동일한 observed query와 여섯 heading으로 기존 floorplan bank와 furnished bank의 acoustic R@1m을 비교한다. Scene별 및 query-pooled 점추정과 paired query bootstrap 95% CI(10,000회, seed 0)를 보고한다. Fused도 같은 GT-depth vision proxy와 score-grid 정규화를 양쪽에 적용한다. 각 encoder의 floorplan bank에서만 3-scene macro fused R@1m 최대의 내부 grid weight(0.05–0.95, 동률 시 작은 weight)를 고르고, 양쪽 bank에 같은 weight를 적용한다. Fused는 scene별, scene macro 및 query-pooled 차이를 보고한다.

음성 대조는 floorplan twin query에 대해 furnished bank에서 acoustic R@1m이 떨어지는지 비교한다. 두 encoder의 각 scene 점추정 및 paired CI를 기록하며 음성 대조의 기대 방향은 모든 scene에서 음수다. 렌더 및 paired 입력 검증이 끝난 고정 셀과 query만으로 판정한다.

- **Go / WIN 2**는 주판정 동료 encoder의 acoustic 차이가 세 scene 모두 ≥ +10.0 pt, fused 차이가 세 scene 모두 > 0이며 macro도 > 0이고, 두 encoder의 음성 대조가 모든 scene에서 음수일 때다. 이 판정의 복제 단위는 사전 고정한 **3개 scene**이다. 완성된 보고서와 5 MB 이하 JSON을 커밋한 뒤 `git push origin ju/geom-acoustic`로 즉시 푸시한다.
- **Else / WIN 1**은 비교 완료 후 Go 기준 미달이다. 결과는 로컬 커밋에 기록한다. 실행 미완료는 WIN 0으로 기록한다.

이 결과는 furnished geometry가 주어진 검증 oracle이다. 배포 시 같은 효과를 내려면 test-time floorplan에도 가구 형상이 필요하다. 기존 canonical extrusion과 furnished native stage의 차이도 함께 포함되므로 가구만의 효과를 분리하려면 후속 matched native-stage 대조가 필요하다. Test split은 사용하지 않는다.

## 관측 결과

| Encoder | Scene | Acoustic R@1m % | Acoustic Δ pt [95% CI] | Fused R@1m % | Fused Δ pt [95% CI] | Reverse control Δ pt [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| colleague | 102344457 | 46.32 → 70.22 | +23.90 [+19.12, +28.86] | 53.12 → 66.73 | +13.60 [+9.38, +17.83] | -20.40 [-24.82, -15.81] |
| colleague | 105515448_173104512 | 28.75 → 65.00 | +36.25 [+31.04, +41.46] | 44.38 → 66.67 | +22.29 [+17.29, +27.29] | -16.88 [-22.71, -11.04] |
| colleague | 108736737_177263406 | 56.62 → 75.59 | +18.97 [+15.00, +23.09] | 64.71 → 77.21 | +12.50 [+8.97, +16.03] | -14.56 [-18.68, -10.59] |
| colleague | Query-pooled | 45.48 → 70.89 | +25.41 [+22.71, +28.17] | 55.28 → 70.89 | +15.61 [+13.20, +18.08] | -17.08 [-19.78, -14.38] |
| twin_s0_ep4 | 102344457 | 50.92 → 74.26 | +23.35 [+18.57, +28.31] | 55.33 → 71.51 | +16.18 [+12.32, +20.04] | -21.14 [-25.55, -16.73] |
| twin_s0_ep4 | 105515448_173104512 | 32.08 → 66.88 | +34.79 [+29.79, +39.79] | 43.12 → 71.67 | +28.54 [+23.75, +33.12] | -18.33 [-23.96, -12.71] |
| twin_s0_ep4 | 108736737_177263406 | 57.06 → 76.91 | +19.85 [+15.88, +23.82] | 65.74 → 78.97 | +13.24 [+10.00, +16.62] | -15.00 [-18.97, -10.88] |
| twin_s0_ep4 | Query-pooled | 48.06 → 73.24 | +25.18 [+22.54, +27.93] | 56.04 → 74.53 | +18.49 [+16.20, +20.77] | -17.90 [-20.54, -15.26] |

floorplan에서 고정한 fused weight와 macro 결과는 `colleague` w=0.65, 3-scene macro fused 54.07 → 70.20% (+16.13 pt) / `twin_s0_ep4` w=0.65, 3-scene macro fused 54.73 → 74.05% (+19.32 pt)다. 표의 pooled CI는 묶은 질의 bootstrap이다.

- 최초 detached 평가는 기본 extractor가 6,151 samples 미만인 RIR 두 개를 거부해 종료됐다. 동료 체크포인트의 학습 설정 `energy_complex_zero_tail_v2`로 평가해 원본 RIR과 고정 셀을 모두 보존했다.
- 배운 점은 주판정 acoustic ≥ +10 pt 3/3, fused 양수 3/3이다. 복제 단위는 사전 고정한 세 scene이다.
- 음성 대조의 twin query 성능은 furnished bank에서 모든 scene에서 예상대로 감소했다.
- 남은 불확실성은 새로운 test scene, 예측 depth와의 fused 성능, native stage 차이의 기여다. Test-time floorplan에 가구 형상이 필요하므로 검증 oracle로 해석한다.
- 시드 재현 전 투자 판정은 **Go / WIN 1**이었다. 주지표 fused의 세 scene 평균은 +16.13 pt, scene 간 표본 SD는 5.36 pt이다. 세 scene으로 공간 재현성을 측정했으며, 학습 시드는 3개 미만이다.

## Cycle 19 등급 재현 · Cycle 13 체크포인트

Cycle 13의 control과 twin을 각각 seed 0, 1, 2에서 평가했다. Seed 0은 ep4, seed 1·2는 ep6이다. 동료 encoder와 `twin_s0_ep4`의 재실행 결과는 기존 JSON의 점수, bootstrap CI, fusion weight와 모두 일치했다.

기존 Cycle 19의 furnished/floorplan bank, 세 val scene의 관측 질의, GT-depth vision proxy, 6 heading과 R@1m을 그대로 사용했다. 각 encoder의 floorplan bank에서만 선택한 weight를 양쪽 bank에 적용했다. 표의 각 셀은 furnished − floorplan의 acoustic / fused Δ(pt)다. 평균과 표본 SD(ddof=1)는 control·twin의 여섯 체크포인트로 계산했다. 동결 동료 encoder는 비교 행으로 표시했다.

| Encoder | Floorplan w | 102344457 acoustic / fused | 105515448_173104512 acoustic / fused | 108736737_177263406 acoustic / fused |
|---|---:|---:|---:|---:|
| `colleague` | 0.65 | +23.90 / +13.60 | +36.25 / +22.29 | +18.97 / +12.50 |
| `control_s0_ep4` | 0.65 | +25.37 / +17.65 | +38.12 / +30.21 | +19.41 / +16.03 |
| `control_s1_ep6` | 0.55 | +26.29 / +12.32 | +39.38 / +29.79 | +18.97 / +15.88 |
| `control_s2_ep6` | 0.55 | +25.00 / +11.03 | +40.21 / +28.54 | +16.91 / +14.56 |
| `twin_s0_ep4` | 0.65 | +23.35 / +16.18 | +34.79 / +28.54 | +19.85 / +13.24 |
| `twin_s1_ep6` | 0.50 | +24.45 / +12.68 | +37.08 / +22.50 | +18.68 / +12.21 |
| `twin_s2_ep6` | 0.65 | +23.90 / +13.24 | +39.58 / +30.42 | +15.44 / +14.41 |
| **6 checkpoint 평균** | — | +24.72 / +13.85 | +38.19 / +28.33 | +18.21 / +14.39 |
| **6 checkpoint 표본 SD** | — | 1.06 / 2.52 | 2.01 / 2.97 | 1.69 / 1.49 |

- ② 여섯 체크포인트 각각에서 acoustic ≥ +10 pt 3/3, fused > 0 pt 3/3.
- ③ 세 scene의 두 지표 모두 여섯 체크포인트가 양수이고 평균 Δ가 표본 SD보다 크다.
- 동일 seed의 두 arm을 먼저 평균낸 3-seed 집계와 arm별 3-seed 집계에서도 각 scene의 두 지표 모두 평균 Δ > 표본 SD다.
- ①과 ④의 주지표 이득 및 floorplan bank 대비 oracle 비교는 기존 Cycle 19 결과에서 충족했다. 역방향 twin query 대조는 일곱 encoder의 모든 scene에서 음수였다.

**최종 등급은 WIN 2다.** 3 scene × 6 encoder seed 재현; test-time floorplan에 가구가 필요한 oracle.

결과와 체크포인트 경로는 첫 줄에 인용한 JSON의 `seed_replication`에 기록했다.
