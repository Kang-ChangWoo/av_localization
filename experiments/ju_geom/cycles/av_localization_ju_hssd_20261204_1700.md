WIN: 0 | Cycle 19 가구 포함 bank의 3-scene 재현 및 fused 효과 사전등록 | src: outputs/hssd_research/furnished_bank_cycle19.json
# Cycle 19 · Furnished bank oracle 재현

가구를 넣은 bank가 Cycle 18의 acoustic 이득을 다른 두 pilot val scene에서도 재현하고 GT-depth vision과의 융합에서도 이득을 낸다는 가설을 등록한다. 기존 `108736737_177263406`의 3,961개 RIR를 재사용한다. `102344457`의 4,017개와 `105515448_173104512`의 6,385개 lite bank 셀에서 base-000 RIR 하나씩 렌더한다. 나머지 다섯 heading은 동일한 channel roll로 만든다. 각 scene의 원래 Observed 가구 형상, 기존 셀 좌표와 query 순서를 유지한다. 두 scene은 CPU worker 8개, nice 10으로 순차 실행한다. 결과는 `outputs/hssd_research/furnished_bank/<scene>/`에 저장한다. Cycle 18의 생산 로그 `outputs/hssd_research/furnished_bank/108736737_177263406/run/status.json`에 기록된 3,961개 / 2,372.17초를 적용하면 약 40분과 64분, 합계 약 104분이다. 이 추정은 렌더에 해당하며 CPU 평가는 이후 진행한다.

동결 동료 encoder를 주판정으로 고정하고 `twin_s0_ep4`에서 동일 비교를 보조 보고한다. 세 scene에서 동일한 observed query와 여섯 heading으로 기존 floorplan bank와 furnished bank의 acoustic R@1m을 비교한다. Scene별 및 query-pooled 점추정과 paired query bootstrap 95% CI(10,000회, seed 0)를 보고한다. Fused도 같은 GT-depth vision proxy와 score-grid 정규화를 양쪽에 적용한다. 각 encoder의 floorplan bank에서만 3-scene macro fused R@1m 최대의 내부 grid weight(0.05–0.95, 동률 시 작은 weight)를 고르고, 양쪽 bank에 같은 weight를 적용한다. Fused는 scene별, scene macro 및 query-pooled 차이를 보고한다.

음성 대조는 floorplan twin query에 대해 furnished bank에서 acoustic R@1m이 떨어지는지 비교한다. 두 encoder의 각 scene 점추정 및 paired CI를 기록하며 음성 대조의 기대 방향은 모든 scene에서 음수다. 렌더 및 paired 입력 검증이 끝난 고정 셀과 query만으로 판정한다.

- **Go / WIN 2**는 주판정 동료 encoder의 acoustic 차이가 세 scene 모두 ≥ +10.0 pt, fused 차이가 세 scene 모두 > 0이며 macro도 > 0이고, 두 encoder의 음성 대조가 모든 scene에서 음수일 때다. 이 판정의 복제 단위는 사전 고정한 **3개 scene**이다. 완성된 보고서와 5 MB 이하 JSON을 커밋한 뒤 `git push origin ju/geom-acoustic`로 즉시 푸시한다.
- **Else / WIN 1**은 비교 완료 후 Go 기준 미달이다. 결과는 로컬 커밋에 기록한다. 실행 미완료는 WIN 0으로 기록한다.

이 결과는 furnished geometry가 주어진 검증 oracle이다. 배포 시 같은 효과를 내려면 test-time floorplan에도 가구 형상이 필요하다. 기존 canonical extrusion과 furnished native stage의 차이도 함께 포함되므로 가구만의 효과를 분리하려면 후속 matched native-stage 대조가 필요하다. Test split은 사용하지 않는다.
