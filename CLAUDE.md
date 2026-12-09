# 로봇 창고 시뮬레이션 콘솔 — Claude Code 안내

석사과정 수업('에이전틱 AI와 디지털 물류') 실습용 Streamlit 콘솔이다.
창고 타입을 고르고 설비·주문을 입력하면 레이아웃을 만들고 SimPy로 운영 KPI를 시뮬레이션한다.
의사결정마다 휴리스틱 또는 Gurobi를 골라 비교한다. 현재 RMFS 전용(다른 창고 타입은 등록하지 않음).

## 실행·테스트
- 콘솔 실행: `streamlit run app.py` (`.streamlit/config.toml`의 runOnSave로 저장 즉시 화면 반영)
- 수정 후 반드시 실행: `python tests/smoke_test.py` — 엔진 전 정책 조합 + 콘솔 5개 페이지(사이드바 메뉴로 오가며 규칙·최적화 시뮬레이션 포함)를 화면 없이 검사
- Gurobi 없는 환경 확인: `WSIM_DISABLE_GUROBI=1 python tests/smoke_test.py`
- 코드로 실행하는 예: `python examples/headless_run.py`

## 구조
- `app.py`: 화면. 창고 타입·파라미터·정책을 레지스트리에서 읽어 자동으로 그린다. 창고 타입별 분기 코드를 넣지 말 것.
  앱 셸: 멀티페이지(`st.navigation`, 메뉴는 사이드바 `nav_item` 하나). 페이지마다 맨 위에 `page_header(설명 한 줄, 자세히, actions=오른쪽 버튼)`. Gurobi 상태는 최적화 페이지 '솔버 설정' 카드, LLM 상태는 AI 도우미 모델 선택 옆(`llm_dot`)·`llm_offline_banner`. 작성자 표기는 `wsim/about.py` 한 곳. 시나리오 유형 배지는 `KIND_LABEL`([휴리스틱]/[최적화]) 하나를 모든 화면이 같이 씀. 페이지 본문은 `if PAGE == "…":` 블록.
  페이지 이동은 `go_page(key)`(콜백 가능) → 다음 실행 맨 위에서 `st.switch_page`. 페이지에 없는 입력칸 값은 Streamlit이 지우므로
  맨 위 KEEP_KEYS/KEEP_PREFIX(':'가 든 키 포함)로 다시 넣어 둠 — 새 입력칸 key를 만들면 여기 규칙에 걸리는지 확인할 것(버튼 key는 넣으면 안 됨).
  시뮬레이션에 넘길 params·policies는 입력칸을 그리기 전에 session_state에서 먼저 채움(param_value·rule_policy).
  색·글꼴·간격 토큰과 공통 CSS는 `styles/console.css` 한 곳(+ `.streamlit/config.toml` [theme]). 그라데이션 쓰지 않음.
  실행 페이지(시뮬레이션(Heuristic)·시뮬레이션(Gurobi)·AI 도우미)는 '공통 화면 부품'(page_header·banner·step_card·eq_row/eq_cols·run_button·metric_cards·result_card·BADGE)을 같이 쓴다. 새 화면도 이 부품으로 만들 것.
- `wsim/registry.py`: `register_warehouse`, `register_policy` 데코레이터 (화면 표시용: `Policy.demo` → '데모' 배지, `Param.note`/`scale`/`enabled_if` → 입력칸 아래 안내·% 표시·조건부 입력, `WarehouseType.run_summary`·`run_group`·`name_parts`·`presets`·`input_checks` → 실행 버튼 요약·실행 설정·자동 이름·예시·입력 검사. 창고 타입별 문구는 app.py가 아니라 여기에 둠)
- `wsim/solver.py`: Gurobi 사용 가능 여부, 제한 라이선스(변수·제약 2000개) 감지
- `wsim/orders.py`: 주문 생성(Zipf 수요, 포아송·웨이브 도착, 기하분포 라인 수)
- `wsim/viz.py`: plotly 그림 / `wsim/palette.py`: 공통 색(AMR 상태 색은 그래프·간트·2D/3D 재생이 같이 씀)
- `wsim/agent.py`: AI 도우미 페이지의 도구 호출 에이전트(판단은 LLM, 계산·검사·판정은 코드. 단순 요청은 LLM 1회 빠른 경로. 화면 표시 이름은 '빠른 응답'/'실험 분석' — response_mode) + 시나리오 결과·두 시나리오 비교 AI 해설(explain_result·explain_pair: 판정·다음 실험은 코드, 문장만 LLM) / `wsim/assistant.py`: 명령 해석·보정 규칙(interpret, 에이전트가 재사용)
- `wsim/rmfs/`: spec(파라미터·의사결정) → layout(그리드 생성) → sim(SimPy, KPI) → policies(정책) → static_plan(정적 MILP)
- `wsim/rmfs/my_policies.py`: 학생 실습용 정책 예제

## 지켜야 할 규칙
- 화면 문구·설명·경고는 한국어로 쓴다.
- 입력칸 툴팁(ⓘ)은 '항목 설명 → (선택형) 선택지별 설명 → ▲ 늘리면 / ▼ 줄이면' 순서. 파라미터는 `Param.help`(설명)·`choices`·`more`·`less`(·`change`)에 쓰고 `Param.tooltip`이 조립한다(AI 도우미는 `help`만 씀). 정책 드롭다운은 `policy_tip`(설명 → 적용 범위 `Decision.scope` → 정책별 설명).
- 쓰이지 않는 입력칸: 그 값을 쓰게 만드는 옵션이 바로 위(같은 카드)에 있으면 회색 비활성 + '○○에서만 사용' 안내(`Param.enabled_if`, 정책 전용 값 `used_by`), 옵션이 다른 카드·페이지에 있으면 숨긴다(예: 최적화 페이지에서 Gurobi로 고른 의사결정이 없으면 솔버 설정 입력칸을 숨김).
- 새 정책은 `@register_policy`로 등록한다. 함수 시그니처는 `wsim/rmfs/policies.py` 맨 위 설명을 따른다.
- Gurobi는 선택 의존성이다. Gurobi 정책은 `requires_gurobi=True`로 등록하고, 실패하면 휴리스틱으로 대체하며 `sim.warn(...)`으로 알린다.
- 기본 설정은 Gurobi 제한 라이선스 안에서 돌아가야 한다.
- 새 창고 타입은 `wsim/rmfs` 구조를 복사해 만들고 `wsim/__init__.py`에서 import한다. 타입이 2개 이상 등록되면 사이드바에 선택 칸이 자동으로 생긴다.
- 시뮬레이션 가정을 바꾸면 `wsim/rmfs/sim.py` 맨 위 docstring과 docs/USER_GUIDE.md의 '모델 가정과 한계'도 함께 고친다.
