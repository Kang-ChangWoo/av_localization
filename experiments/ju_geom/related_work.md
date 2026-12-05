# HSSD 선행연구 참고문헌

## 가장 가까운 연구

- **Auris.** Danyil Butkovskyi, Harshvardhan Takawale, Nirupam Roy. *Auris: Indoor Sound Source Localization by Learning What the Floor Plan Leaves Out*. arXiv:2612.02041v1, 2026년 12월. 알려진 수신기 자세의 연속 녹음과 평면도로 외부 음원의 위치를 추정한다. 음원 후보별로 미분 가능한 파동 시뮬레이터 안에서 누락 형상을 Gaussian primitive로 추론 시점에 최적화한다. [arXiv](https://arxiv.org/abs/2612.02041v1), [원문 §3.3–3.4](https://arxiv.org/html/2612.02041v1#S3.SS3)
- **Real Acoustic Fields (RAF).** Ziyang Chen, Israel D. Gebru, Christian Richardt, Anurag Kumar, William Laney, Andrew Owens, Alexander Richard. *Real Acoustic Fields: An Audio-Visual Room Acoustics Dataset and Benchmark*. CVPR 2024, arXiv:2403.18821v1. 같은 방의 가구 유무에 따른 실측 RIR을 제공하고, 주어진 음원·수신기 위치 사이의 RIR 합성을 평가한다. [arXiv](https://arxiv.org/abs/2403.18821v1)
- **AcousticAgent.** Zhiqi Ai, Han Cheng, Shiyi Mu, Yongjin Zhou, Shugong Xu. *AcousticAgent: A Floorplan-Centric Simulation Platform for Distributed Multi-Room Speech Processing*. arXiv:2610.22936v2, 2026. 평면도를 가구와 재질을 포함한 편집 가능한 3D 장면으로 구성하고 다실 RIR을 합성한다. §4.1 Fig. 4는 가구 유무에 따른 전파 경로를 시각화한다. §4.2.1 Table 1의 위치 추정은 **음원이 있는 방의 분류**다. 20/10/5 dB SNR에서 GCC-FP는 **92.5/89.9/84.0%**, GCC-Euclidean은 **81.9/80.6/76.5%**였다. 이 수치는 문과 방의 연결을 반영한 조향 모델의 비교다. [arXiv](https://arxiv.org/abs/2610.22936v2), [§4.1](https://arxiv.org/html/2610.22936v2#S4.SS1), [§4.2.1](https://arxiv.org/html/2610.22936v2#S4.SS2.SSS1)

## 관련 참고문헌

- Changan Chen, Rui Wang, Christoph Vogel, Marc Pollefeys. *F³Loc: Fusion and Filtering for Floorplan Localization*. CVPR 2024, arXiv:2403.03370. 단일 영상 및 다중 시점 depth 예측과 시간 필터링을 결합하는 평면도 기반 시각 자기 위치 추정. [arXiv](https://arxiv.org/abs/2403.03370)
- Matthias Wüest, Francis Engelmann, Ondrej Miksik, Marc Pollefeys, Daniel Barath. *UnLoc: Leveraging Depth Uncertainties for Floorplan Localization*. ICLR 2026, arXiv:2509.11301. 예측 depth의 불확실성을 관측 모델에 명시한 평면도 기반 시각 자기 위치 추정. [arXiv](https://arxiv.org/abs/2509.11301), [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/59883a1524bf58cf2dd86d0fc8d499e2-Abstract-Conference.html)
- Changan Chen et al. *SoundSpaces 2.0: A Simulation Platform for Visual-Acoustic Learning*. NeurIPS 2022, arXiv:2206.08312. 3D mesh의 기하 기반 음향을 임의의 음원·마이크 위치에서 렌더링하는 시뮬레이션 기반. [arXiv](https://arxiv.org/abs/2206.08312)
- Senthil Purushwalkam et al. *Audio-Visual Floorplan Reconstruction*. ICCV 2021, arXiv:2012.15470. 소수 관측점의 시각 및 반향 단서를 결합해 평면도를 복원한다. [arXiv](https://arxiv.org/abs/2012.15470)
- Ruoxi Jia, Ming Jin, Costas J. Spanos. *SoundLoc: Acoustic Method for Indoor Localization without Infrastructure*. 2014, arXiv:1407.4409. 실내 음향 특성을 이용한 방 단위 위치 추정. [arXiv](https://arxiv.org/abs/1407.4409)
- Inmo Yeon, Iljoo Jeong, Seungchul Lee, Jung-Woo Choi. *EchoScan: Scanning Complex Room Geometries via Acoustic Echoes*. 2024, arXiv:2310.11728. 다채널 RIR의 반향으로 복잡한 방 형상을 추정한다. [arXiv](https://arxiv.org/abs/2310.11728)
- Stefan Fichna, Steven van de Par, Bernhard U. Seeber, Stephan D. Ewert. *Perceptual Evaluation of Acoustic Level of Detail in Virtual Acoustic Environments*. arXiv:2512.02891 (2025), *Acoustics* 8(1), 9 (2026). 초기 반사와 방 형상을 단순화했을 때 청취 지각이 어떻게 달라지는지 평가한다. [arXiv](https://arxiv.org/abs/2512.02891), [출판본](https://www.mdpi.com/2624-599X/8/1/9)
- Maria Pettersson, Fredrik Ljunggren, Christian Simmons. *The effect of furniture when measuring reverberation times at low frequencies from 31.5 Hz*. *Building and Environment* 223, 109480 (2022). 가구 유무에 따른 저주파 잔향 시간의 실측 연구. [DOI](https://doi.org/10.1016/j.buildenv.2022.109480), [대학 저장소](https://ltu.diva-portal.org/smash/record.jsf?pid=diva2%3A1688134)

## 원문 확인

2026-12-05에 Auris와 RAF의 arXiv v1 PDF와 HTML을 확인했다. 페이지는 arXiv v1 PDF 기준이다.

### Auris

- **실측 종점과 평균의 차이.** 실측은 가구가 있는 한 층 구역의 보행 3회다. Walk 2에서 Auris의 두 초기화는 모두 종점 오차 **1.0 m**, 평면도 baseline은 **10.4 m**였다(§4 평가 요약 p. 8, §4.5 p. 11, Fig. 10 p. 12는 13번째 관측 시점). 보행 중 관측별 평균 오차는 Table 2(p. 11)에서 Walk 1 **2.45/2.18 m 대 4.11 m**, Walk 2 **3.85/3.11 m 대 7.07 m**, Walk 3 **2.17/2.51 m 대 2.40 m**였다. 각 쌍은 Auris의 두 초기화이며 대조군은 같은 녹음을 쓰는 구조-only 평면도 모델이다. 실측에서 가구를 제거해 반복한 측정은 보고되지 않았다. [PDF p. 8](https://arxiv.org/pdf/2612.02041v1#page=8), [§4.2](https://arxiv.org/html/2612.02041v1#S4.SS2), [§4.5](https://arxiv.org/html/2612.02041v1#S4.SS5), [Fig. 10 PDF p. 12](https://arxiv.org/pdf/2612.02041v1#page=12)
- **시뮬레이션의 형상 상한.** 층마다 벽과 같은 음향 속성을 부여한 숨은 물체 **2–12개**를 두고, 물체가 있는 장면에서 합성한 같은 녹음으로 비교했다(§4.1 p. 9). 사전에 선별한 *reachable* 75개 층의 12개 관측 평균 위치 오차는 실제 누락 물체를 넣은 *objects known* **0.00 m**, Auris **2.38 m**, 구조-only 평면도 **2.82 m**였다(Auris 대 평면도 Wilcoxon **p = 0.0002**). 한 번이라도 1 m 이내인 층은 각각 **75/75, 75/75, 68/75**, 마지막 관측에서 1 m 이내인 층은 **75/75, 62/75, 64/75**였다(§4.4 pp. 10–11, Table 1과 Fig. 8 p. 11). *Objects known*은 녹음 합성과 점수 계산에 동일 솔버를 쓴 시뮬레이션 상한이다. [§4.1](https://arxiv.org/html/2612.02041v1#S4.SS1), [§4.4 및 Table 1](https://arxiv.org/html/2612.02041v1#S4.SS4), [PDF p. 11](https://arxiv.org/pdf/2612.02041v1#page=11)
- **전체 층과 하위 집단.** 끝까지 완료한 197개 층에서 Auris 대 구조-only 평균 오차는 **2.31 m 대 2.45 m**(p = 0.055)였고, 한 번이라도 1 m 이내는 **179/197 대 155/197**, 마지막 관측은 **135/197 대 139/197**였다(§4 pp. 8, 11). 쉬운 55개 층에서는 평균 **1.18 m 대 0.58 m**, 어려운 *unreachable* 67개 층에서는 **3.15 m 대 3.57 m**(p = 0.00005)였다. §4.6 Table 3(p. 12)은 형상 추가 패널티·주파수 일정·primitive densification을 바꾼 수치다. 가구 proxy의 형상 해상도나 배치 오차별 localization 수치는 찾지 못했다. [§4 평가 요약](https://arxiv.org/html/2612.02041v1#S4), [§4.4](https://arxiv.org/html/2612.02041v1#S4.SS4), [§4.6](https://arxiv.org/html/2612.02041v1#S4.SS6)

### Real Acoustic Fields

- **실측 규모.** §3.1 *Captured data*(p. 3)는 같은 방에서 빈 상태 **47,000 RIR**, 가구가 있는 상태 **39,000 RIR**, 각 RIR 길이 **4 s**를 보고한다. 음원·수신기 위치는 RIR의 기록 메타데이터다(부록 A.3 p. 13). [§3.1](https://arxiv.org/html/2403.18821v1#S3.SS1.SSS0.Px3), [PDF p. 3](https://arxiv.org/pdf/2403.18821#page=3), [부록 A.3](https://arxiv.org/html/2403.18821v1#A3)
- **가구 대조와 평가 지표.** 부록 A.1 *Empty versus furnished room*(p. 12)은 조건별로 학습한 INRAS++의 RIR을 비교한다. Fig. 7(p. 13)은 같은 음원·수신기 위치의 합성 파형 **4쌍**을, Fig. 8(p. 13)은 수집 RIR의 RT60 분포를 보여준다. §5.1 Table 2(p. 6)의 수치는 두 조건을 평균한 RIR 합성 품질(STFT, C50, EDT, T60 오차)과 저장·추론 비용이다. §5와 부록 A.1–A.3에서 가구 유무에 따른 음원 또는 관측자 위치 추정 오차·정확도는 찾지 못했다. [§5.1](https://arxiv.org/html/2403.18821v1#S5.SS1), [부록 A.1](https://arxiv.org/html/2403.18821v1#A1.SS0.SSS0.Px3), [Figs. 7–8 PDF p. 13](https://arxiv.org/pdf/2403.18821#page=13)

## Auris와 HSSD 비교

| 비교 축 | Auris | HSSD |
|---|---|---|
| 추정 대상과 관측 | 알려진 수신기 자세를 따라 누적한 녹음에서 외부 음원 좌표 추정 | 자기 위치 후보마다 미리 렌더링한 반향 bank를 질의 반향으로 검색하고 시각 점수와 융합 |
| 가구 정보 | 음원 가설마다 추론 중 Gaussian primitive를 최적화. 시뮬레이션에서 실제 숨은 물체를 포함한 상한도 제시 | 구조-only와 GT 가구 형상 bank를 비교하고 proxy 형상·가구 위치를 교란 |
| 지표 | 음원 좌표 오차(m), 보행 중 또는 종점의 1 m 이내 도달 | 질의별 자기 위치 R@1m, acoustic 및 고정 vision과의 fused 점수 |

Auris는 누락 형상의 정량적 영향을 이미 보고했다. HSSD에서 차별화할 결과는 **자기 위치 검색에서의 bank 대조, 형상·배치 정밀도에 따른 이득 회복률, 고정된 예측 vision과 융합한 경우의 변화**다. 공통 과제에서 직접 비교하려면 Auris의 형상 최적화를 관측자 위치 후보에 맞게 재정식화하고, 같은 HSSD 장면·질의·입력 정보·후보 격자·vision 점수로 empty bank, 형상 보정, GT furnished oracle의 R@1m과 위치 오차를 보고할 수 있다. 현재 표는 원문과 기존 HSSD 결과의 프로토콜 비교다. [Auris §3.3–3.4](https://arxiv.org/html/2612.02041v1#S3.SS3)

## HSSD 수치와 비교 조건

- **Bank oracle.** HSSD pilot val 3장면의 lite acoustic R@1m 변화는 **+18.97, +23.90, +36.25 pp**다. Full protocol에서는 한 pilot val 장면(680개 질의, 36 headings)에서 acoustic **62.35 → 89.26%**(+26.91 pp), fused **87.65 → 96.32%**(+8.68 pp, paired-query 95% CI [6.32, 11.03] pp)였다. 두 bank에 동일한 예측 UnLoc 점수와 고정 음향 가중치 0.15를 사용했다. 음향 질의는 furnished 장면에서 생성했으며 구조-only bank와 native furnished bank 사이에는 가구 외 stage 차이도 남아 있다. [Cycle 19 JSON](results/furnished_bank_cycle19.json). Full 원본은 n1 작업본의 `experiments/ju_geom/results/furnished_bank_full_cycle20.json`이다.
- **형상·배치 ablation.** 한 pilot val 장면의 lite 평가에서 동료 encoder의 회복률은 `(proxy R@1m − 구조-only R@1m) / (완전 furnished R@1m − 구조-only R@1m)`이다. 실제 footprint와 높이를 쓴 box는 **7.8%**를 회복했다. 큰 가구 convex hull은 정확 배치에서 **32.0%**(+6.08 pp), 수평축별 SD 0.10 m의 Gaussian 교란에서 **29.5%**(+5.59 pp)를 회복했다(각 3회, R@1m 변화의 실행 간 SD **1.78/4.24 pp**). 전체 가구 원본 mesh를 같은 방식으로 교란한 별도 단일 실행 쌍은 SD 0.10 m에서 **34.9%**, SD 0.30 m에서 **10.1%**였다. 0.30 m 조건의 acoustic 이득 **+1.91 pp**는 paired-query 95% CI **[−2.21, +5.88] pp**였다. n1 작업본 `experiments/ju_geom/results/`의 `box_bank_cycle21b.json`, `fidelity_ladder_cycle22.json`, `annotation_spec_cycle23.json`, `placement_replication_cycle24.json`을 대조했다.

- **최저비용 재현 후보는 Replica/VisualEchoes다.** 0.5 m 격자의 1,740개 위치 × 4방향에서 RGB-D와 자기 발신 binaural RIR을 제공한다(탐색 가능 위치 RIR 압축본 0.77 GB). 이를 질의로 쓰고, 한 장면부터 같은 렌더러·마이크로 구조-only 및 furnished 후보 bank를 별도 생성해 같은 RIR의 자기 검색을 피한다. [VisualEchoes](https://github.com/facebookresearch/VisualEchoes) · [격자 사양](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123510018-supp.pdf)
- **Matterport3D와 HSSD-hab.** SoundSpaces 1.0은 Matterport3D 실내 스캔에 1 m 격자 RIR을 제공한다. HSSD-hab은 가구 개체와 구조 mesh를 제공하며 공식 배포에서 사전 계산된 RIR bank는 확인하지 못했다. [SoundSpaces 데이터](https://github.com/facebookresearch/sound-spaces/blob/main/soundspaces/README.md) · [HSSD-hab](https://huggingface.co/datasets/hssd/hssd-hab)
- **실측 대조는 RAF.** 같은 방의 empty/furnished OBJ와 조밀한 실측 RIR이 있어 고정 음원 조건에서 수신기 위치를 검색할 수 있다. 별도 스피커와 무지향 마이크로 측정해 HSSD의 자기 발신 설정과 차이가 있다. [RAF 배포](https://github.com/facebookresearch/real-acoustic-fields)
- **AcousticRooms.** 가구 표면이 구분된 260개 방의 mesh와 30만 개 이상의 Treble 단채널 RIR을 제공한다. 음원과 수신기 간격이 최소 0.5 m라 자기 발신 배열을 재현하려면 다시 렌더해야 한다. [배포·배치 조건](https://github.com/facebookresearch/AcousticRooms)
- **공정한 기준선.** 동일한 구조-only bank에서 학습 매처와 정규화한 초기 다채널 반향 상관 매처 중 validation 승자를 고른다. 같은 HSSD split·질의·위치/방향 후보·UnLoc 점수·렌더/튜닝 예산에서 acoustic/fused R@1m을 보고한다. Auris는 알려진 수신기에서 외부 음원을 찾으며 공식 코드 공개는 미확인이다. SoundSpaces 2.0 렌더링 코드는 공개돼 있다. [Auris](https://arxiv.org/html/2612.02041v1) · [SoundSpaces 코드](https://github.com/facebookresearch/sound-spaces)
- **대안 프레이밍.** 로봇의 이전 RGB-D 순회로 평면도에 정합한 TSDF mesh를 만들고 별도 순회에서 재위치 추정한다. 피복률과 정합 오차(m)에 따라 구조-only 대비 furnished oracle의 R@1m 이득을 얼마나 회복하는지 측정한다. [Open3D RGB-D 재구성](https://www.open3d.org/html/tutorial/reconstruction_system/system_overview.html)
