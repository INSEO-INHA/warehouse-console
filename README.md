# Warehouse Sim — LLM 에이전트 + 최적화 솔버 + 이산사건 시뮬레이션으로 만든 로봇 창고(RMFS) 운영 콘솔

> **English summary** — An interactive console for **Robotic Mobile Fulfillment Systems** (Kiva-style goods-to-person warehouses).
> A **SimPy discrete-event simulator** models AMRs, pods and pick stations; each operational decision
> (pod selection, robot assignment, path planning, pod return, …) can be switched between **heuristics** and
> **Gurobi MILP** models solved online at every decision epoch; and a **local LLM agent** (qwen3:4b via Ollama)
> answers natural-language questions such as *"How many AMRs do we need?"* by planning experiments and calling the
> simulator and solver as tools. Principle: **the LLM decides what to try — code computes, checks and judges.**
> Built with Python · Streamlit · SimPy · Gurobi · SciPy · Plotly · Ollama. ~8,000 lines, headless smoke-tested.

![AMR 움직임 재생](docs/images/replay.gif)

<sub>시뮬레이션 결과를 그대로 재생한 화면. 원 = AMR, 색칸 = Pod(진할수록 수요 높음), 아래 WS0–WS3 = 피킹 스테이션.</sub>

---

## 1. 왜 만들었나

로봇 창고(RMFS)는 AMR이 선반(Pod)을 통째로 들어 작업자에게 가져오는 방식입니다.
운영 성능은 **AMR 몇 대**, **어떤 Pod를 먼저 부를지**, **어느 로봇을 보낼지**, **경로 충돌을 어떻게 피할지** 같은
여러 의사결정이 맞물려 정해지는데, 현장 담당자가 이 조합을 직접 실험해 보기는 어렵습니다.

이 프로젝트는 세 가지를 한 화면에 묶어 **"설정 → 시뮬레이션 → 최적화 비교 → 자연어 질문"** 흐름을 만듭니다.

| 구성 요소 | 역할 | 구현 |
|---|---|---|
| **시뮬레이터** | 창고 레이아웃을 자동 생성하고 주문 도착부터 피킹·반납까지 이산사건 시뮬레이션 | SimPy, NumPy |
| **최적화** | 결정 시점마다 Pod 선택·로봇 배정을 MILP로 풀고, 주문 묶음 단위의 정적 최적해와 휴리스틱을 비교 | Gurobi (선택), SciPy 헝가리안 |
| **LLM 에이전트** | "AMR 몇 대가 적정이야?" 같은 질문에 실험을 계획하고 시뮬레이터·솔버를 도구로 불러 답함 | 로컬 LLM(qwen3:4b, Ollama), 도구 호출(ReAct) |

## 2. 아키텍처

```mermaid
flowchart LR
    U([사용자]) -->|설정·실행| UI[Streamlit 콘솔<br/>app.py]
    U -->|자연어 질문| AG[LLM 에이전트<br/>wsim/agent.py]
    AG -->|도구 호출| T{{도구<br/>change_settings · run_experiments<br/>run_optimization · run_static_plan<br/>propose_settings …}}
    T --> SIM
    UI --> REG[정책 레지스트리<br/>wsim/registry.py]
    REG --> SIM[SimPy 시뮬레이터<br/>wsim/rmfs/sim.py]
    SIM -->|결정 시점마다| POL[의사결정 정책<br/>휴리스틱 · Gurobi MILP]
    POL --> SIM
    SIM --> KPI[KPI · 판정<br/>wsim/summary.py]
    KPI --> UI
    KPI -->|숫자 검증된 결과| AG
    SIM --> RP[움직임 재생 2D/3D<br/>replay.py]
```

- **정책 플러그인 구조**: `@register_policy` 데코레이터 하나로 새 휴리스틱이 콘솔 드롭다운에 바로 나타납니다. 화면 코드(`app.py`)는 창고 타입·정책을 레지스트리에서 읽어 그리므로 수정할 필요가 없습니다.
- **의사결정 지점 9개**: SKU 보관 배치, 주문 릴리즈, 주문→스테이션, Pod 선택, 로봇 배정, 경로 탐색(맨해튼 / A\* / 예약 기반 Cooperative A\*로 충돌·교착 처리), Pod 시퀀싱, 다중 스테이션 방문, Pod 반납 위치.
- **Gurobi 없이도 동작**: 솔버가 없거나 제한 라이선스 한도(변수·제약 2,000개)를 넘으면 실행 전에 예상 모델 크기를 계산해 막고 휴리스틱으로 계속합니다.

## 3. 핵심 기술 포인트

### 3-1. 시뮬레이션 루프 안에서 도는 MILP
결정 시점마다 그 순간의 하위 문제를 Gurobi로 풉니다. 예: **Pod 선택(최적 커버)** — 후보 (pod, station) 조합 $c$를 고르는 $y_c$와 라인 커버 $w_{lc}$로

$$\max \sum_{c}\sum_{l\in L_c} w_{lc} - \lambda \sum_c \frac{d_c}{d_{\max}}\,y_c \quad \text{s.t. 라인당 1회 커버, Pod당 1개 스테이션, 유휴 AMR 수·스테이션 버퍼 용량 제한}$$

로봇 배정(할당 MILP)과 주문 묶음 단위의 **makespan 최소화 정적 계획 MILP**까지 3개 모델의 전체 수식은 [docs/gurobi_models.tex](docs/gurobi_models.tex)에 있습니다.

### 3-2. "판단은 LLM, 계산·검사·판정은 코드"
작은 로컬 모델(4B)도 믿을 수 있게 쓰도록 설계했습니다.
- **JSON 스키마로 응답 형식 강제** (Ollama `format`) — 생각 모드를 끌 수 없는 qwen3:4b에서도 도구 호출이 깨지지 않음
- **병목·gap·포화 판정은 코드가 계산**하고 LLM은 해석만. 답변에 넘겨준 값에 없는 숫자가 나오면 `⚠ 확인 필요` 표시
- **빠른 경로**: 설정 변경·값 조회는 LLM 1회 호출로 끝내고 문장은 코드가 생성 (첫 요청 이후 9–11초)
- **안전장치**: 실험은 설정 복사본으로만 실행, 솔버 도구 질문당 2회 제한, 예상 모델이 라이선스 한도를 넘으면 실행 전에 줄일 파라미터를 안내, 설정 변경은 사용자가 [적용]을 눌러야 반영

### 3-3. 통계적으로 정직한 비교
시드를 바꿔 반복 실행하고 평균 ± 95% 신뢰구간으로 비교합니다. 구간이 겹치면 "차이 불확실"로 표시해 난수 때문에 생긴 차이를 개선으로 오해하지 않도록 했습니다.

## 4. 결과

아래 수치는 모두 `python examples/benchmark.py`로 다시 만들 수 있습니다 (시드 10개, CSV는 [docs/benchmark/](docs/benchmark/)).
기본 창고: 3×8 블록, 보관 위치 240칸, Pod 204개, SKU 500종, 피킹 스테이션 4개.

### ① AMR 대수 산정 — 병목이 AMR에서 스테이션으로 넘어가는 지점

![AMR sweep](docs/images/amr_sweep.png)

| AMR 수 | 5 | 10 | 15 | 20 | **25** | 30 |
|---|---|---|---|---|---|---|
| 처리량 (주문/h, 도착 800/h) | 258 | 438 | 562 | 676 | **712** | 701 |
| 평균 주문 사이클 (분) | 23.9 | 16.2 | 11.0 | 6.7 | **5.5** | 5.9 |
| 스테이션 가동률 (%) | 35 | 61 | 79 | 94 | **99.7** | 99.7 |

→ 25대 이후로는 AMR을 늘려도 처리량이 늘지 않습니다. 스테이션 가동률이 99.7%로 포화되어 **병목이 스테이션으로 이동**했기 때문이며, 이 시점부터는 AMR 추가보다 스테이션 증설이 효과적이라는 판단을 시뮬레이션으로 근거 있게 내릴 수 있습니다. (AI 도우미에 *"AMR 몇 대가 적정이야?"* 라고 물으면 에이전트가 이 실험을 스스로 계획해 같은 결론을 냅니다.)

### ② 휴리스틱 vs Gurobi 최적해 (정적 계획, 주문 12건 · AMR 4대)

| | 최선 휴리스틱 | Gurobi MILP |
|---|---|---|
| makespan (10개 인스턴스 평균) | 132.5초 | **127.5초** (10건 모두 최적해 증명) |
| 최적성 gap | 평균 **3.9%**, 최대 6.4% | 0% |

→ "최대 커버 Greedy + LPT" 휴리스틱이 최적해에 4% 이내로 근접함을 확인했습니다. 즉 이 규모에서는 휴리스틱이 실용적이고, 솔버는 **휴리스틱의 품질을 검증하는 기준선** 역할을 합니다.

### ③ 동적 시뮬레이션에서 정책 비교 (AMR 15대 · 주문 600/h)

![Policy comparison](docs/images/policy_compare.png)

| 정책 (Pod 선택 / 로봇 배정) | 처리량 (주문/h) | AMR 주행 (km/h·대) | 빈차 주행 (%) | 결정당 계산 (ms) |
|---|---|---|---|---|
| 선착순+최근접 / 선착순 | 580 ± 23 | 2.35 | 36.8 | 0.03 |
| 최대 커버 Greedy / 최근접 | 572 ± 20 | 2.40 | 33.6 | 0.17 |
| 최대 커버 Greedy / 헝가리안 | 574 ± 22 | 2.39 | 33.5 | 0.16 |
| **Gurobi 최적 커버 / 헝가리안** | 567 ± 26 | **2.34** | **33.5** | 2.44 |

→ 결정 시점별 MILP는 AMR 주행거리를 Greedy 대비 약 2% 줄였지만, **처리량 차이는 시드 간 편차 안에 있어 유의하지 않았습니다.**
매 순간 최적인 결정(근시안적 최적)이 전체 성능 향상으로 바로 이어지지 않는다는 점, 그리고 그 판단을 신뢰구간으로 확인해야 한다는 점이 이 프로젝트에서 얻은 핵심 인사이트입니다.

## 5. 화면

| 창고 설정 · 레이아웃 자동 생성 | Gurobi 최적화 시뮬레이션 |
|---|---|
| ![](docs/images/ui_warehouse.png) | ![](docs/images/ui_gurobi.png) |

| 시나리오 비교 (규칙 vs 최적화) | AMR 움직임 재생 |
|---|---|
| ![](docs/images/ui_compare.png) | ![](docs/images/ui_replay.png) |

## 6. 실행 방법

Python 3.10 이상.

```bash
pip install -r requirements.txt
streamlit run app.py              # 콘솔 실행 (브라우저가 열림)
python examples/headless_run.py   # 화면 없이 코드로 실행
python examples/benchmark.py      # README의 결과 표·그래프 재생성
python tests/smoke_test.py        # 전 정책 조합 + 콘솔 5개 페이지 헤드리스 검사
```

- **Gurobi (선택)**: `pip install gurobipy`의 제한 라이선스로 기본 설정이 돌아갑니다. 없으면 휴리스틱만으로 동작합니다.
- **AI 도우미 (선택)**: [Ollama](https://ollama.com) 설치 후 `ollama pull qwen3:4b`. 주소·모델은 `WSIM_OLLAMA_URL`, `WSIM_LLM_MODEL` 환경변수로 바꿀 수 있습니다.

## 7. 폴더 구조

```
app.py                     Streamlit 콘솔 (레지스트리를 읽어 화면 자동 생성)
wsim/registry.py           창고 타입·의사결정·정책 등록 (플러그인 구조)
wsim/agent.py              LLM 에이전트 (도구 호출 · 실험 계획 · 판정 검증)
wsim/summary.py            처리율·포화·병목 판정
wsim/rmfs/sim.py           SimPy 이산사건 시뮬레이션과 KPI
wsim/rmfs/policies.py      휴리스틱 · Gurobi MILP 정책
wsim/rmfs/paths.py         맨해튼 · A* · 예약 기반 시공간 A*
wsim/rmfs/static_plan.py   정적 계획 MILP (makespan 최소화)
wsim/rmfs/layout.py        레이아웃 자동 생성
wsim/rmfs/replay*.{py,html} 움직임 재생 2D / 3D (Three.js)
examples/                  헤드리스 실행 · 벤치마크
tests/smoke_test.py        엔진 + 콘솔 통합 테스트
docs/USER_GUIDE.md         화면·정책·모델 가정 상세 설명서
docs/gurobi_models.tex     MILP 3개 수식
```

## 8. 모델 가정과 한계

결과는 절대값보다 **시나리오 간 상대 비교**로 해석해야 합니다. 이동은 격자 단위(가감속 없음), 배터리·충전과 재고 소진은 모델에 없음,
의사결정 계산 시간은 시뮬레이션 시계에 반영되지 않음, 동적 최적화는 결정 시점별 근시안적 최적입니다.
전체 가정은 [docs/USER_GUIDE.md](docs/USER_GUIDE.md#5-모델-가정과-한계)에 정리했습니다.

## 9. 만든 사람

**김인서** · 물류전문대학원 석사과정 · 수업 '에이전틱 AI와 디지털 물류' 프로젝트로 시작해 개인 프로젝트로 확장
GitHub [@INSEO-INHA](https://github.com/INSEO-INHA)
