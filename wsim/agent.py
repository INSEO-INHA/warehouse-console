"""도구 호출 에이전트 (ReAct): 로컬 LLM이 시뮬레이터 도구를 여러 번 불러 질문에 답한다.

흐름 (한 질문당)
1. LLM에 질문 + 도구 설명을 보낸다. LLM은 매번 {"thought", "tool", "args"} JSON 하나로 답한다.
   (Ollama `format`에 JSON 스키마를 줘서 형식을 강제한다. 설치된 qwen3:4b는 생각 모드를 끌 수 없는 버전이라
    기본 도구 호출(tools)을 쓰면 긴 영어 추론이 섞여 한 단계에 수십 초~수 분 걸린다. 형식 강제는 그런 일이 없다.)
2. tool이 도구 이름이면 코드가 실행하고 결과(JSON)를 다시 LLM에 넘긴다. → 반복
3. tool이 "answer"면 args.text가 최종 답변이다.
   최대 단계(MAX_STEPS)를 넘으면 "answer"만 고를 수 있게 해서 한 번 더 부른다.

빠른 경로 (FAST_TOOLS)
- 첫 LLM 호출에서 고른 도구가 change_settings / get_setting / get_last_result이고 결과가 정상이면,
  두 번째 LLM 호출 없이 코드가 답변 문장을 만들어 끝낸다(LLM 1회). 예전 '빠른 명령' 모드만큼 빠르다.
- 결과가 오류면 빠른 경로를 쓰지 않고, 결과를 LLM에 돌려 다음 단계로 진행한다. 결과 dict의 fast_path로 구분.
- 화면 표시 이름: 시뮬레이션을 새로 돌리지 않는 처리는 '⚡ 빠른 응답', 분석 도구(ANALYSIS_TOOLS)를 쓴 처리는
  '🧪 실험 분석'(response_mode). 이 이름은 화면용이고 도구 선택(라우팅)에는 쓰지 않는다.

도구 (빠른 응답)
- change_settings : 사용자가 직접 지시한 설정 변경. assistant.interpret()로 검사·보정한다
                    (증감/목표값 구분, 모호한 수량 되묻기, 한글 숫자, 선택지·정책 이름 보완, 범위 검사).
                    결과는 변경 제안(proposal)이고, run이면 사용자가 적용한 뒤 바로 시뮬레이션을 실행한다.
                    run은 문장에 '실행·돌려' 같은 말이 있을 때만 켠다(코드가 확인).
- get_setting     : 현재 설정 값 (assistant.get_value_text)
- get_last_result : 콘솔에서 마지막으로 실행한 ▶️ 시뮬레이션(Heuristic) 결과의 KPI (run_agent의 last_kpi)

도구 (실험 분석)
- run_experiments : 현재 설정에서 일부만 바꾼 실험 여러 개를 한 번에 실행하고 KPI 표를 돌려준다.
                    '현재 설정'은 자동으로 함께 돌린다. 같은 설정은 다시 돌리지 않는다(캐시).
                    표에 병목 판정, 스테이션별 가동률, AMR 상태 비율까지 넣어 get_run_details를 부를 일을 줄였다
                    (작은 모델이 필요 없이 그 단계를 자주 불러 한 단계(10~20초)씩 늘어났음).
- get_run_details : 실행한 실험 하나의 스테이션별 가동률, AMR 상태 비율, 경고
- propose_settings: 실험 결과를 근거로 한 추천(이유 포함). 실제 변경은 화면에서 사용자가 '적용'을 눌러야 한다.
                    (사용자가 직접 지시한 변경은 change_settings. 두 도구 모두 같은 제안 형식을 쓴다)
- run_optimization: 동적 시뮬레이션에서 의사결정 1~2개(Pod 선택·로봇 배정)를 Gurobi 정책으로 바꿔 실행하고,
                    같은 설정의 규칙 기반 결과('현재 설정', 캐시 재사용)와 KPI·차이(%)·솔버 기록을 나란히 돌려준다.
                    의사결정 → Gurobi 정책 이름은 코드가 레지스트리에서 찾는다(LLM은 정책 이름을 쓰지 않음).
                    실행 전에 solver_size_estimate로 모델 크기를 보고, 제한 라이선스에서 '보통' 크기가 한도를 넘으면 거절한다.
- run_static_plan : 주문 묶음 하나로 휴리스틱 조합 전체와 Gurobi MILP 최적해를 비교한다(static_plan.run_static).
                    최적성 gap(%) = (휴리스틱 − MILP) / MILP 은 코드가 계산한다. instance 같은 큰 객체는 LLM에 보내지 않는다.

판단은 LLM, 계산·검사·판정(병목, gap, 라이선스 한도)은 코드가 한다.
솔버 도구 결과 맨 앞의 '요약'은 코드가 만든 판정 문장이고, 실제로 쓴 솔버 설정도 함께 적는다.
(시험 중 4b 모델이 묻지도 않은 재최적화 주기 60초를 스스로 넣어 처리량이 −11%로 떨어진 일이 있었다.
 지시만으로는 막히지 않아, 질문에 '재최적화·주기'나 '시간 제한'이라는 말이 없으면 코드가 그 값을 무시하고
 현재 설정 값을 쓴다(SOLVER_WORDS). 쓴 설정은 요약에 드러낸다.)

안전장치
- 이 모듈은 콘솔 설정을 직접 바꾸지 않는다. 실험은 복사본으로 돌린다.
- 파라미터 이름·범위·선택지·정책 이름을 코드가 검사하고, 틀리면 오류 문장을 LLM에 돌려줘 고치게 한다.
- run_experiments는 규칙(휴리스틱) 정책만 쓴다. Gurobi는 run_optimization·run_static_plan으로만 쓴다.
- 솔버 도구: Gurobi가 없거나 WSIM_DISABLE_GUROBI=1이면 error를 돌려주고 에이전트는 규칙 결과로 계속한다.
  시간 상한(결정 시점당 DYN_TIME_MAX초, 정적 계획 STATIC_TIME_MAX초), 질문 하나당 SOLVER_CALLS_MAX회,
  정적 계획 규모 상한(STATIC_ORDERS_MAX, STATIC_ROBOTS_MAX: 제한 라이선스 2000개 안에서 풀리는 값).
- 병목 판정은 LLM이 아니라 코드가 한다(가동률 기준).
- 실험 이름도 코드가 바꾼 값으로 붙인다(작은 모델이 예시 이름을 그대로 베끼는 일이 잦았음).

창고 타입과 무관하게 레지스트리(Param, Decision)와 wt.api.run_simulation만 쓴다.
환경변수는 assistant 모듈과 같다: WSIM_OLLAMA_URL, WSIM_LLM_MODEL.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from . import assistant
from .assistant import DEFAULT_MODEL, DEFAULT_URL, _fmt
from .solver import RESTRICTED_LIMIT, gurobi_status

MAX_STEPS = 6          # 도구를 부를 수 있는 LLM 호출 수
MAX_EXPERIMENTS = 6    # run_experiments 한 번에 돌릴 수 있는 실험 수 ('현재 설정' 제외)
BASE_NAME = "현재 설정"
THOUGHT_MAX = 50      # thought 최대 글자 수 (Ollama가 스키마 maxLength로 강제 → 생성 시간 단축)
ANSWER_MAX = 600      # 최종 답변 최대 글자 수
NUM_CTX = 8192        # assistant 모듈과 같게 둠 (다르면 모드를 바꿀 때마다 모델을 다시 올림)

# 표에 넣을 KPI (짧은 이름 → 시뮬레이션 KPI 이름)
KPI_COLS = {
    "처리량(주문/h)": "처리량 (주문/시간)",
    "평균 사이클(분)": "평균 주문 사이클 타임 (분)",
    "P95 사이클(분)": "P95 주문 사이클 타임 (분)",
    "AMR 가동률(%)": "AMR 평균 가동률 (%)",
    "스테이션 가동률(%)": "스테이션 평균 가동률 (%)",
    "빈차 주행(%)": "빈차 주행 비율 (%)",
    "도착 주문": "도착 주문 수",
    "종료 시 대기 주문": "종료 시 대기 주문 수",
}
BUSY = 85.0  # 가동률(%)이 이 값 이상이면 병목 후보

# 솔버 도구 상한
DYN_TIME_MAX = 5.0       # 동적 최적화: 결정 시점당 시간 제한 최대(초)
STATIC_TIME_MAX = 30.0   # 정적 계획: 시간 제한 최대(초)
STATIC_TIME_DEFAULT = 10.0
STATIC_ORDERS_MAX = 20   # 정적 계획 주문 수 상한 (주문 20·AMR 6 ≈ 변수 1,000개, 주문 30·AMR 8은 2,000개 초과)
STATIC_ROBOTS_MAX = 6
SOLVER_CALLS_MAX = 2     # 질문 하나당 솔버 도구 호출 수
SOLVER_GROUP = "솔버 설정"
# 질문에 이 낱말이 있을 때만 LLM이 넣은 솔버 설정 값을 씀
SOLVER_WORDS = {"solver_time_limit": ("시간 제한", "제한 시간", "time limit", "타임리밋"),
                "reopt_interval": ("재최적화", "주기", "reopt")}
# 모델 크기를 줄이려면 바꿀 파라미터 (solver_size_estimate의 모델 이름에 들어 있는 낱말 → 파라미터)
SHRINK_HINT = {"Pod 선택": ["n_stations", "station_capacity", "mean_lines"],
               "로봇 배정": ["n_robots", "station_buffer"]}


# ----------------------------------------------------------------------------- 응답 형식 (JSON 스키마)
TOOL_NAMES = ["change_settings", "get_setting", "get_last_result",
              "run_experiments", "get_run_details", "propose_settings", "run_optimization", "run_static_plan"]
FAST_TOOLS = {"change_settings", "get_setting", "get_last_result"}   # 결과가 정상이면 LLM 1회로 끝냄
ANALYSIS_TOOLS = set(TOOL_NAMES) - FAST_TOOLS                          # 하나라도 쓰면 화면에 '실험 분석'으로 표시
MODE_FAST, MODE_ANALYSIS = "빠른 응답", "실험 분석"                     # 화면 표시 이름 (라우팅과 무관)
RUN_WORDS = re.compile(r"실행|돌려|돌리|돌려봐|시뮬레이션 해|run", re.I)   # change_settings의 run은 이 말이 있을 때만


def solver_decisions(wt) -> dict:
    """Gurobi 정책이 있는 의사결정 → 그 Gurobi 정책 이름 (레지스트리에서 찾음)."""
    out = {}
    for dk, d in wt.decisions.items():
        g = [n for n, q in d.policies.items() if q.requires_gurobi]
        if g:
            out[dk] = g[0]
    return out


def step_schema(wt, final: bool = False) -> dict:
    """LLM 한 단계의 응답 형식. final=True면 answer만 고를 수 있음."""
    change = {"type": "object", "required": ["key", "value"],
              "properties": {"key": {"type": "string", "enum": [p.key for p in wt.params]},
                             "op": {"type": "string", "enum": ["set", "add"]},
                             "value": {"type": ["number", "string"]}}}
    policy = {"type": "object", "required": ["decision", "policy"],
              "properties": {"decision": {"type": "string", "enum": list(wt.decisions)},
                             "policy": {"type": "string"}}}
    exp = {"type": "object", "required": ["changes", "policies"],
           "properties": {"changes": {"type": "array", "items": change},
                          "policies": {"type": "array", "items": policy}}}
    return {"type": "object", "required": ["thought", "tool", "args"], "properties": {
        "thought": {"type": "string", "maxLength": THOUGHT_MAX},
        "tool": {"type": "string", "enum": ["answer"] if final else TOOL_NAMES + ["answer"]},
        "args": {"type": "object", "properties": {
            "experiments": {"type": "array", "items": exp},
            "name": {"type": "string"},
            "changes": {"type": "array", "items": change},
            "policies": {"type": "array", "items": policy},
            "reason": {"type": "string", "maxLength": 120},
            "decisions": {"type": "array", "items": {"type": "string", "enum": list(solver_decisions(wt)) or ["none"]}},
            "solver_time_limit": {"type": "number"},
            "reopt_interval": {"type": "number"},
            "n_orders": {"type": "integer"},
            "n_robots": {"type": "integer"},
            "time_limit": {"type": "number"},
            "run": {"type": "boolean"},
            "query": {"type": "string"},
            "text": {"type": "string", "maxLength": ANSWER_MAX}}}}}


def _example_lines(wt, n: int = 6) -> str:
    """wt.chat_examples(빠른 명령용 예시)를 에이전트 도구 호출 형식으로 바꿈. 프롬프트가 길어지지 않게 n개만."""
    out = []
    for text, o in getattr(wt, "chat_examples", []):
        act = o.get("action", "none")
        if act == "get_value":
            call = {"tool": "get_setting", "args": {"query": o.get("query", "")}}
        elif act == "get_kpi":
            call = {"tool": "get_last_result", "args": {"query": ""}}
        elif act == "clarify":
            call = {"tool": "change_settings", "args": {"changes": [], "policies": [], "run": False}}
        elif o.get("changes") or o.get("policies"):
            call = {"tool": "change_settings", "args": {"changes": o.get("changes", []), "policies": o.get("policies", []),
                                                        "run": act == "run"}}
        else:
            continue
        out.append((text, call))
    keys = {p.key for p in wt.params}
    extra = [("처리량 얼마 나왔어?", {"tool": "get_last_result", "args": {"query": "처리량"}})]
    if "n_stations" in keys:    # 실행 요청 예시
        extra.insert(0, ("스테이션 6개로 하고 돌려봐", {"tool": "change_settings", "args": {
            "changes": [{"key": "n_stations", "op": "set", "value": 6}], "policies": [], "run": True}}))
    if "n_robots" in keys:      # 분석 예시 (적정 대수는 솔버가 아니라 실험으로)
        extra.append(("(AMR이 15대일 때) AMR 몇 대가 적정이야?", {"tool": "run_experiments", "args": {"experiments": [
            {"changes": [{"key": "n_robots", "value": v}], "policies": []} for v in (10, 20, 25)]}}))
    # 되묻기 예시는 코드가 처리하므로 빼고, 증감·정책 변경·나머지 순으로 골고루 고름
    cs = [e for e in out if e[1]["tool"] != "change_settings" or e[1]["args"]["changes"] or e[1]["args"]["policies"]]
    first = lambda f: [e for e in cs if f(e)][:1]   # noqa: E731
    pick = first(lambda e: any(c.get("op") == "add" for c in e[1]["args"].get("changes", []))) \
        + first(lambda e: e[1]["args"].get("policies"))
    pick += [e for e in cs if e not in pick]
    out = pick[:max(1, n - len(extra))] + extra
    return "\n".join(f"입력: {t} → {json.dumps(c, ensure_ascii=False)}" for t, c in out)


def system_prompt(wt, params: dict, policies: dict) -> str:
    rows = []
    for p in wt.params:
        if p.group == "솔버 설정":
            continue
        extra = f" 선택지 {p.options}" if p.options else f" 범위 {_fmt(p.min)}~{_fmt(p.max)}"
        rows.append(f"- {p.key}: {p.label} (현재 {_fmt(params.get(p.key, p.default))},{extra})")
    decs = []
    for dk, d in wt.decisions.items():
        opts = ", ".join(f"{n}={q.label}" for n, q in d.policies.items() if not q.requires_gurobi)
        decs.append(f"- {dk}: {d.label} (현재 {policies.get(dk, d.default)}) 선택지: {opts}")
    examples = _example_lines(wt)
    gs = gurobi_status()
    gstat = gs["message"] if gs["available"] else f"사용 불가({gs['message']}) — 솔버 도구는 쓰지 말고 규칙 결과로 답한다."
    sdec = ", ".join(f'"{dk}"' for dk in solver_decisions(wt)) + " 중 1~2개"
    return f"""너는 '{wt.label}' 창고 시뮬레이터를 다루는 분석 에이전트다. 한국어로 답한다.
도구로 시뮬레이션을 직접 돌려 근거를 만든 뒤 답한다.

매 단계 JSON 하나로 답한다: {{"thought": "다음에 할 일 한 문장", "tool": 도구 이름, "args": {{...}}}}
도구 (바로 처리)
- change_settings  args: {{"changes": [{{"key": 파라미터 key, "op": "set"|"add", "value": 값}}], "policies": [{{"decision": ..., "policy": ...}}], "run": false}}
    사용자가 직접 지시한 설정 변경. 콘솔이 검사·보정한 뒤 사용자에게 적용 버튼으로 보여 준다.
- get_setting      args: {{"query": 파라미터 key 또는 decision 이름}}  현재 설정 값
- get_last_result  args: {{"query": 묻는 KPI 낱말}}  콘솔에서 마지막으로 실행한 시뮬레이션 결과
도구 (분석)
- run_experiments  args: {{"experiments": [{{"changes": [{{"key": 파라미터 key, "value": 값}}], "policies": []}}, ...]}}
    현재 설정에서 적은 값만 바꾼 실험들을 시뮬레이션하고 KPI 표를 돌려준다. 실험 하나에 바꿀 값만 넣는다. 최대 {MAX_EXPERIMENTS}개.
    정책을 바꿀 때는 "changes": [], "policies": [{{"decision": decision 이름, "policy": policy 이름}}]
    결과 표에 병목, 스테이션별 가동률, AMR 상태 비율이 함께 나온다.
- get_run_details  args: {{"name": "실험 이름"}}  실행한 실험의 세부 결과(경고, AMR 가동률 범위 등). 표로 부족할 때만
- propose_settings args: {{"changes": [...], "policies": [...], "reason": "한 줄 이유"}}  실험 결과를 근거로 한 추천
- run_optimization args: {{"decisions": [{sdec}], "solver_time_limit": 선택(초), "reopt_interval": 선택(초)}}
    고른 의사결정을 Gurobi로 풀어 동적 시뮬레이션하고, 같은 설정의 규칙 기반 결과와 KPI·차이(%)·솔버 기록을 돌려준다.
    solver_time_limit, reopt_interval은 사용자가 그 값을 말했을 때만 넣는다(넣지 않으면 현재 설정 값).
    reopt_interval을 넣으면 결정을 그 주기로 모아서 내리므로 결과가 크게 달라진다.
- run_static_plan  args: {{"n_orders": 12, "n_robots": 4, "time_limit": 선택(초)}}
    주문 묶음 하나로 휴리스틱 조합들과 Gurobi 최적해의 makespan을 비교하고 최적성 gap(%)을 돌려준다.
- answer           args: {{"text": "최종 답변"}}  사용자에게 답하고 끝낸다
Gurobi 상태: {gstat}

도구 고르는 기준 (먼저 판단)
- "AMR 3대 더", "스테이션 6개로", "경로는 A*로", "…하고 돌려줘" 같은 직접 지시 → change_settings 한 번.
  run은 '실행', '돌려' 같은 말이 있을 때만 true.
- "지금 AMR 몇 대야?" 같은 설정 값 질문 → get_setting
- "처리량 얼마 나왔어?" 같은 방금 실행한 결과 질문 → get_last_result
- 비교·추천·적정값·병목·솔버 판단 → 아래 분석 도구 (run_experiments, run_optimization, run_static_plan …)
- 인사·잡담·정책 설명은 바로 answer.

change_settings 변환 규칙
- 값을 정해서 말하면 op="set". "3대 더 늘려", "2개 줄여"처럼 증감이면 op="add", value=증감량(줄이면 음수).
- "1000건으로 올려", "3으로 줄여"처럼 숫자 뒤에 '로/으로'가 붙으면 목표값이므로 op="set".
- 비율은 소수로(20% → 0.2), 시간은 파라미터 단위에 맞춘다(2시간 → 120분).
- 선택지가 있는 파라미터는 changes에 선택지 키로 쓴다. 정책은 policies에 decision과 policy 이름으로 쓴다.
- 사용자가 말하지 않은 항목은 넣지 않는다. "좀", "많이"처럼 수량이 없으면 값을 지어내지 말고 changes를 비운다.
예시
{examples}

작업 방법
1. KPI 수치, 비교, '몇 대가 적당한가', '병목이 어디인가' 같은 질문은 반드시 run_experiments로 확인한다. 수치를 지어내지 않는다.
2. 비교할 실험은 run_experiments 한 번에 모두 넣는다. '{BASE_NAME}'은 자동으로 포함되니 따로 넣지 않는다.
   각 실험은 현재 설정에서 changes/policies에 적은 값만 바꾼 것이다.
3. 결과 표의 '병목' 열은 코드가 가동률로 판정한 값이다. 그대로 쓴다.
   좋은 결과 = 처리량이 높고, 사이클 타임이 짧고, 종료 시 대기 주문이 적은 것. 가동률이 높다고 좋은 것이 아니다.
   처리량이 모두 비슷하면 주문량(수요)보다 처리 능력이 커서 차이가 안 나는 것이다. 그때는 사이클 타임으로 비교한다.
   '정책 N개 비교'를 요청하면 현재 정책을 뺀 나머지 정책을 실험으로 넣는다(현재 정책은 '{BASE_NAME}' 행).
4. 사용자가 추천·개선을 원하면, 실험으로 확인한 설정을 propose_settings로 제안한다. 설정은 사용자가 직접 적용한다.
4-1. 솔버가 필요한지 판단한다.
   · "규칙이 최적해와 얼마나 차이 나나", "개선 여지가 있나" → run_static_plan
   · "Gurobi로 풀면 KPI가 좋아지나", "솔버를 쓸 가치가 있나" → run_optimization
   · 적정 대수·병목·정책 비교 같은 일반 질문은 run_experiments(솔버 불필요)
   · 솔버 도구는 질문 하나에 {SOLVER_CALLS_MAX}번까지. 오류가 오면 규칙 결과로 답한다.
   · 솔버 도구 결과의 '요약'은 코드가 계산한 판정과 숫자다. 답변의 결론과 숫자는 '요약'을 그대로 따른다.
   · 솔버 결과를 답할 때는 한계를 한 문장으로 밝힌다: 동적은 '결정 시점별 근시안적 최적',
     정적은 '순서·대기·충돌을 뺀 부하 균형 완화 모델'.
5. 도구는 꼭 필요한 만큼만 쓴다(보통 1번). 사용자가 말하지 않은 실험은 넣지 않는다. 설정 값만 묻는 질문이나 인사는 아래 표를 보고 바로 answer로 답한다.
   thought는 짧게 한 문장.
6. 최종 답변(answer): 결론을 먼저 한 문장으로, 그다음 근거 수치 2~4개(도구 결과에 있는 숫자만). 4문장 이내. 표 전체를 다시 쓰지 않는다.

파라미터 (key: 이름, 현재 값, 범위)
{chr(10).join(rows)}

의사결정 정책 (decision: 이름, 현재, 선택지 policy=이름)
{chr(10).join(decs)}
"""


# ----------------------------------------------------------------------------- LLM 호출
def chat_llm(messages: list, schema: dict, model: str = DEFAULT_MODEL, url: str = DEFAULT_URL,
             timeout: float = 240.0) -> dict:
    """Ollama /api/chat 한 번. 스키마에 맞는 JSON(dict)을 돌려준다."""
    body = {"model": model, "stream": False, "think": False, "keep_alive": "30m", "messages": messages,
            "format": schema, "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 900}}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"Ollama 오류 ({e.code}): {detail}") from e
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"Ollama({url})에 연결할 수 없습니다: {e}") from e
    try:
        out = json.loads(res["message"]["content"])
    except (KeyError, ValueError) as e:
        raise RuntimeError("모델 응답을 JSON으로 읽을 수 없습니다(응답이 너무 길었을 수 있음).") from e
    return out if isinstance(out, dict) else {}


# ----------------------------------------------------------------------------- 도구 실행
class Toolbox:
    """도구 실행기. 콘솔의 현재 설정 복사본 위에서만 실험한다."""

    def __init__(self, wt, params: dict, policies: dict, question: str | None = None, last_kpi: dict | None = None):
        self.wt, self.params, self.policies = wt, dict(params), dict(policies)
        self.last_kpi = last_kpi   # 콘솔에서 마지막으로 실행한 시뮬레이션의 KPI (없으면 None)
        self.question = question   # 사용자 질문 (None이면 인자 검사를 건너뜀: 코드에서 직접 부를 때)
        self.pmap = {p.key: p for p in wt.params}
        self.runs: dict[str, dict] = {}      # 실험 이름 → {row, res, params, policies, diff}
        self._cache: dict[str, str] = {}     # 설정 지문 → 실험 이름
        self.proposal: dict | None = None
        self.sim_count, self.sim_time = 0, 0.0
        self.solver_calls = 0
        self.static: dict | None = None      # 마지막 정적 계획 요약
        self.on_progress = None              # 화면 진행 표시용 콜백 (순번, 전체, 실험 이름). 계산에는 영향 없음

    def _progress(self, i, n, name):
        if self.on_progress:
            self.on_progress(i, n, name)

    # --- 검사
    def _value(self, key, value):
        p = self.pmap.get(key)
        if p is None:
            return None, f"'{key}'라는 파라미터는 없습니다."
        if p.group == "솔버 설정":
            return None, f"'{p.label}'은 최적화 시뮬레이션 전용이라 여기서는 바꿀 수 없습니다."
        if p.options:
            if value in p.options:
                return value, None
            for k, lab in p.options.items():
                if str(value) == str(lab) or str(value) in str(lab):
                    return k, None
            return None, f"{p.label}의 선택지는 {list(p.options)}입니다 ('{value}' 없음)."
        try:
            v = float(str(value).replace(",", "").replace("%", ""))
        except ValueError:
            return None, f"{p.label}에는 숫자가 필요합니다 ('{value}')."
        if p.min is not None and v < p.min or p.max is not None and v > p.max:
            return None, f"{p.label}은 {_fmt(p.min)}~{_fmt(p.max)} 범위여야 합니다 ({_fmt(v)})."
        return (v if isinstance(p.default, float) else int(round(v))), None

    def _policy(self, dk, name):
        d = self.wt.decisions.get(dk)
        if d is None:
            return None, f"'{dk}'라는 의사결정은 없습니다."
        rules = {n: q for n, q in d.policies.items() if not q.requires_gurobi}
        if name in rules:
            return name, None
        for n, q in rules.items():
            if str(name) == q.label or str(name) in q.label:
                return n, None
        if name in d.policies:
            return None, f"'{d.policies[name].label}'은 Gurobi 정책이라 시뮬레이션(Gurobi) 페이지에서만 씁니다."
        return None, f"{d.label}의 선택지는 {list(rules)}입니다 ('{name}' 없음)."

    def _build(self, changes, policies):
        p, pol, diff, errs = dict(self.params), dict(self.policies), [], []
        for c in changes or []:
            v, err = self._value(c.get("key"), c.get("value"))
            if err:
                errs.append(err)
            elif v != p.get(c["key"]):
                p[c["key"]] = v
                diff.append({"kind": "param", "key": c["key"], "old": self.params.get(c["key"]), "new": v})
        for c in policies or []:
            v, err = self._policy(c.get("decision"), c.get("policy"))
            if err:
                errs.append(err)
            elif v != pol.get(c["decision"]):
                pol[c["decision"]] = v
                diff.append({"kind": "policy", "key": c["decision"], "old": self.policies.get(c["decision"]), "new": v})
        return p, pol, diff, errs

    def label(self, kind, key, v):
        if kind == "policy":
            d = self.wt.decisions[key]
            return d.label, d.policies[v].label if v in d.policies else str(v)
        p = self.pmap[key]
        return p.short_label, (p.options.get(v, v) if p.options else _fmt(v))

    def diff_text(self, diff):
        if not diff:
            return BASE_NAME
        return ", ".join("{} {}".format(*self.label(d["kind"], d["key"], d["new"])) for d in diff)

    # --- 실행
    def _simulate(self, name, p, pol, diff):
        key = json.dumps([p, pol], sort_keys=True, default=str)
        if key in self._cache:
            return self._cache[key]
        t = time.time()
        res = self.wt.api.run_simulation(p, pol)
        self.sim_count += 1
        self.sim_time += time.time() - t
        k = res["kpi"]
        row = {"실험": name}
        for short, full in KPI_COLS.items():
            v = k.get(full)
            row[short] = None if v is None else round(float(v), 1)
        amr, st = row["AMR 가동률(%)"] or 0, row["스테이션 가동률(%)"] or 0
        row["병목"] = ("AMR" if amr >= st else "스테이션") if max(amr, st) >= BUSY else "여유"
        row["스테이션별 가동률(%)"] = [round(float(u)) for u in res.get("station_util", [])]
        share = sorted((res.get("state_share") or {}).items(), key=lambda kv: -kv[1])[:4]
        row["AMR 상태 상위(%)"] = ", ".join(f"{k} {100 * v:.0f}" for k, v in share)
        self.runs[name] = {"row": row, "res": res, "params": p, "policies": pol, "diff": diff}
        self._cache[key] = name
        return name

    def run_experiments(self, experiments=None, **_):
        if not isinstance(experiments, list) or not experiments:
            return {"error": "experiments에 실험을 하나 이상 넣어 주세요."}
        rows, errors = [], []
        total = 1 + sum(isinstance(e, dict) for e in experiments[:MAX_EXPERIMENTS])
        self._progress(1, total, BASE_NAME)
        base = self._simulate(BASE_NAME, dict(self.params), dict(self.policies), [])
        names = [base]
        for i, e in enumerate(experiments[:MAX_EXPERIMENTS]):
            if not isinstance(e, dict):
                continue
            p, pol, diff, errs = self._build(e.get("changes"), e.get("policies"))
            if errs:
                errors.append(f"[실험 {i + 1}] " + " / ".join(errs))
                continue
            if not diff:
                errors.append(f"[실험 {i + 1}] 현재 설정과 같아서 따로 돌리지 않았습니다(현재 값은 '{BASE_NAME}' 행).")
                continue
            self._progress(min(len(names) + 1, total), total, self.diff_text(diff)[:40])
            names.append(self._simulate(self.diff_text(diff)[:40], p, pol, diff))
        touched = {(d["kind"], d["key"]) for n in names for d in self.runs[n]["diff"]}
        base_vals = ", ".join("{} {}".format(*self.label(k, key, self.policies[key] if k == "policy" else self.params[key]))
                              for k, key in sorted(touched))
        for n in dict.fromkeys(names):
            r = self.runs[n]
            rows.append(dict(r["row"], 설정=self.diff_text(r["diff"]) if r["diff"] else f"현재 값: {base_vals or '변경 없음'}"))
        out = {"results": rows}
        if len(experiments) > MAX_EXPERIMENTS:
            errors.append(f"실험은 한 번에 {MAX_EXPERIMENTS}개까지만 돌렸습니다.")
        if errors:
            out["errors"] = errors
        out["note"] = f"병목: 가동률 {BUSY:g}% 이상인 자원(AMR/스테이션 중 높은 쪽), 둘 다 낮으면 '여유'."
        return out

    def get_run_details(self, name=None, **_):
        r = self.runs.get(str(name))
        if r is None:
            return {"error": f"'{name}' 실험이 없습니다. 실행한 실험: {list(self.runs)}"}
        res = r["res"]
        share = res.get("state_share") or {}
        return {"실험": name, "변경": self.diff_text(r["diff"]),
                "스테이션별 가동률(%)": [round(float(u), 1) for u in res.get("station_util", [])],
                "AMR 상태 비율(%)": {k: round(float(v), 1) for k, v in share.items()},
                "AMR 가동률 최소~최대(%)": [round(float(min(res["robot_util"])), 1), round(float(max(res["robot_util"])), 1)]
                if res.get("robot_util") else None,
                "Pod 방문당 피킹 라인": round(float(res["kpi"].get("Pod 방문당 피킹 라인 수", 0)), 2),
                "경고": res.get("warnings", [])[:3],
                **({"솔버 기록": _solver_summary(res)} if res.get("solver_stats") else {})}

    # --- 솔버 도구
    def _solver_gate(self):
        gs = gurobi_status()
        if not gs["available"]:
            return f"Gurobi를 쓸 수 없어 규칙 결과만 가능합니다. ({gs['message']})"
        if self.solver_calls >= SOLVER_CALLS_MAX:
            return f"솔버 도구는 질문 하나에 {SOLVER_CALLS_MAX}번까지만 쓸 수 있습니다. 지금까지의 결과로 답해 주세요."
        return None

    def run_optimization(self, decisions=None, name=None, solver_time_limit=None, reopt_interval=None, **_):
        err = self._solver_gate()
        if err:
            return {"error": err}
        smap = solver_decisions(self.wt)
        decs = [d for d in dict.fromkeys(decisions if isinstance(decisions, list) else [decisions]) if d]
        bad = [d for d in decs if d not in smap]
        if not decs or bad or len(decs) > 2:
            return {"error": f"decisions에는 {list(smap)} 중 1~2개를 넣어 주세요" + (f" ('{bad[0]}' 없음)." if bad else ".")}
        p, pol, diff = dict(self.params), dict(self.policies), []
        for dk in decs:
            pol[dk] = smap[dk]
            diff.append({"kind": "policy", "key": dk, "old": self.policies.get(dk), "new": smap[dk]})
        notes = []
        for key, v, hi in (("solver_time_limit", solver_time_limit, DYN_TIME_MAX), ("reopt_interval", reopt_interval, None)):
            prm = self.pmap.get(key)
            if prm is None:
                continue
            # 질문에 그 설정 이야기가 없는데 LLM이 값을 넣었으면 무시 (작은 모델이 예시 값을 채워 넣는 일을 막음)
            if v is not None and self.question is not None and not any(w in self.question for w in SOLVER_WORDS[key]):
                notes.append(f"질문에 {prm.label} 이야기가 없어 LLM이 넣은 값({_fmt(v)})은 쓰지 않고 현재 설정 값을 썼습니다.")
                v = None
            if v is None:
                v = p.get(key, prm.default)
            try:
                v = float(v)
            except (TypeError, ValueError):
                return {"error": f"{prm.label}에는 숫자가 필요합니다 ('{v}')."}
            lo_, hi_ = float(prm.min), float(prm.max if hi is None else min(hi, prm.max))
            v = min(max(v, lo_), hi_)
            if v != self.params.get(key, prm.default):
                diff.append({"kind": "param", "key": key, "old": self.params.get(key, prm.default), "new": v})
            p[key] = v
        # 실행 전 모델 크기 확인 (제한 라이선스에서 '보통' 크기가 한도를 넘으면 거절)
        layout = self.wt.api.build_layout(p, pol.get("storage_assignment"))
        est = self.wt.api.solver_size_estimate(p, pol, layout)
        if gurobi_status()["restricted"]:
            over = [r for r in est if max(r["변수 수 (보통)"], r["제약 수 (보통)"]) > RESTRICTED_LIMIT]
            if over:
                hints = sorted({h for r in over for k, hs in SHRINK_HINT.items() if k in r["모델"] for h in hs})
                return {"error": "예상 모델 크기가 제한 라이선스 한도(변수·제약 " + f"{RESTRICTED_LIMIT}개)를 넘어 실행하지 않았습니다: "
                        + "; ".join(f"{r['모델']} 변수 {r['변수 수 (보통)']}·제약 {r['제약 수 (보통)']}(보통)" for r in over)
                        + ". 줄일 수 있는 파라미터: " + ", ".join(f"{h}({self.pmap[h].label})" for h in hints if h in self.pmap),
                        "예상 모델 크기": est}
        self.solver_calls += 1
        self._progress(1, 2, BASE_NAME)
        base = self._simulate(BASE_NAME, dict(self.params), dict(self.policies), [])
        label = "Gurobi: " + " + ".join(self.wt.decisions[dk].label for dk in decs)
        self._progress(2, 2, label)
        opt = self._simulate(str(name or label)[:40], p, pol, diff)
        rb, ro = self.runs[base]["row"], self.runs[opt]["row"]
        delta = {}
        for c in KPI_COLS:
            a, b = rb.get(c), ro.get(c)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
                delta[c] = round(100.0 * (b - a) / abs(a), 1)
        rows = [dict(rb, 설정=f"규칙 ({', '.join(self.label('policy', dk, self.policies.get(dk))[1] for dk in decs)})"),
                dict(ro, 설정=self.diff_text(diff))]
        used = ", ".join(f"{self.pmap[k].label} {_fmt(p[k])}" for k in ("solver_time_limit", "reopt_interval") if k in self.pmap)
        return {"요약": _opt_summary(rb, ro, delta) + f" 솔버 설정: {used}.", "results": rows, "차이(%) (Gurobi − 규칙) / 규칙": delta,
                "솔버 기록": _solver_summary(self.runs[opt]["res"]), "예상 모델 크기": est,
                "경고": self.runs[opt]["res"].get("warnings", [])[:3], **({"안내": notes} if notes else {}),
                "note": "동적 최적화는 결정 시점마다 그 순간의 하위 문제만 최적으로 푼다(결정 시점별 근시안적 최적)."}

    def run_static_plan(self, n_orders=12, n_robots=4, time_limit=None, **_):
        err = self._solver_gate()
        if err:
            return {"error": err}
        notes = []

        def clamp(v, default, lo, hi, label, cast):
            try:
                v = cast(default if v is None else v)
            except (TypeError, ValueError):
                v = cast(default)
            if v > hi:
                notes.append(f"{label}를 상한 {hi:g}로 줄였습니다(제한 라이선스·시간 안에서 풀리는 크기).")
            return min(max(v, lo), hi)

        n_orders = clamp(n_orders, 12, 1, STATIC_ORDERS_MAX, "주문 수", int)
        n_robots = clamp(n_robots, 4, 1, STATIC_ROBOTS_MAX, "AMR 수", int)
        tl = clamp(time_limit, STATIC_TIME_DEFAULT, 1.0, STATIC_TIME_MAX, "시간 제한(초)", float)
        self.solver_calls += 1
        layout = self.wt.api.build_layout(self.params, self.policies.get("storage_assignment"))
        t = time.time()
        res = self.wt.api.run_static(layout, self.params, n_orders, n_robots, time_limit=tl)
        self.sim_time += time.time() - t
        milp = res.get("milp") or {}
        heur = sorted(({"방법": h["method"], "makespan(초)": round(float(h["makespan"]), 1),
                        "Pod 방문 수": int(h["n_visits"]), "총 이동시간(초)": round(float(h["sum_trip"]), 1)}
                       for h in res["heuristics"]), key=lambda r: r["makespan(초)"])
        out = {"주문 수": res["n_orders"], "라인 수": res["n_lines"], "AMR 수": n_robots, "시간 제한(초)": tl,
               "휴리스틱": heur, "최선 휴리스틱": heur[0]["방법"]}
        if milp.get("ok"):
            ms = float(milp["makespan"])
            for h in heur:
                h["gap(%)"] = round(100.0 * (h["makespan(초)"] - ms) / ms, 1) if ms > 0 else None
            out["MILP"] = {"makespan(초)": round(ms, 1), "상태": "최적" if milp.get("optimal") else "시간 제한(현재까지 최선해)",
                           "풀이 시간(초)": round(float(milp.get("time_ms", 0)) / 1000, 2),
                           "변수 수": int(milp.get("n_vars", 0)), "제약 수": int(milp.get("n_constrs", 0)),
                           "솔버 MIP gap(%)": round(float(milp.get("mip_gap", 0)), 2)}
            out["최적성 gap(%) (최선 휴리스틱 − MILP) / MILP"] = heur[0]["gap(%)"]
            out = {"요약": f"주문 {res['n_orders']}건·AMR {n_robots}대: 최선 휴리스틱({heur[0]['방법']}) makespan "
                           f"{heur[0]['makespan(초)']:g}초, Gurobi MILP {round(ms, 1):g}초({out['MILP']['상태']}) "
                           f"→ 최적성 gap {heur[0]['gap(%)']:g}%. 가장 나쁜 휴리스틱 gap {heur[-1]['gap(%)']:g}%.", **out}
        else:
            out["MILP"] = {"상태": "실패", "이유": milp.get("message", "알 수 없음")}
            out = {"요약": f"MILP를 풀지 못했습니다({out['MILP']['이유']}). 최선 휴리스틱은 {heur[0]['방법']} "
                           f"makespan {heur[0]['makespan(초)']:g}초입니다.", **out}
        if notes:
            out["안내"] = notes
        out["note"] = ("정적 계획은 주문 묶음 하나에 대한 부하 균형 완화 모델이다"
                       "(makespan = max(로봇별 이동시간 합, 스테이션별 작업시간 합), 순서·대기·충돌은 빠짐).")
        self.static = out
        return out

    def propose_settings(self, changes=None, policies=None, reason="", **_):
        p, pol, diff, errs = self._build(changes, policies)
        if errs:
            return {"error": " / ".join(errs)}
        if not diff:
            return {"error": "현재 설정과 같은 제안입니다. 바꿀 값을 넣어 주세요."}
        self.proposal = {"changes": diff, "reason": str(reason)[:300]}
        return {"ok": True, "message": "제안을 화면에 표시했습니다. 이제 사용자에게 최종 답변을 하세요."}

    # --- 빠른 응답 도구 (빠른 경로)
    def change_settings(self, changes=None, policies=None, run=False, **_):
        """사용자가 직접 지시한 변경을 assistant.interpret로 검사·보정해 제안으로 만든다."""
        q = self.question or ""
        run = bool(run) and bool(RUN_WORDS.search(q))   # '실행·돌려' 말이 없으면 실행하지 않음
        # op를 빠뜨리면(작은 모델이 자주 그럼: 'AMR 3대 더'가 15 → 3이 됨) set으로 채운 뒤 interpret가 문장으로 보정
        changes = [dict(c, op=c.get("op") if c.get("op") in ("set", "add") else "set")
                   for c in (changes or []) if isinstance(c, dict)]
        out = {"changes": changes, "policies": policies or [], "action": "run" if run else "none", "query": ""}
        allowed = {dk: [n for n, pol in d.policies.items() if not pol.requires_gurobi]   # 시뮬레이션 탭 정책은 규칙만
                   for dk, d in self.wt.decisions.items()}
        pr = assistant.interpret(self.wt, q, out, self.params, self.policies, allowed)
        notes = pr["notes"]
        vague = not pr["changes"] and any(w in q for w in assistant._VAGUE) and not assistant._has_number(q)
        if pr["action"] == "clarify" or vague:
            msg = "얼마나 바꿀지 숫자로 말씀해 주세요. 예: *AMR 5대 더*, *시간당 주문 600으로*"
            return {"ok": True, "clarify": True, "message": msg, "notes": notes,
                    "answer": msg + "".join(f"\n\nℹ️ {n}" for n in notes)}
        if not pr["changes"] and not run:
            return {"error": "바꿀 설정을 찾지 못했습니다." + (" " + " / ".join(notes) if notes else ""), "notes": notes}
        diff = [{"kind": c["kind"], "key": c["key"], "old": c["old"], "new": c["new"], "note": c.get("note", "")}
                for c in pr["changes"]]
        self.proposal = {"changes": diff, "reason": "", "run": run, "notes": notes}
        items = ", ".join("{} {} → {}".format(self.label(d["kind"], d["key"], d["old"])[0],
                                              self.label(d["kind"], d["key"], d["old"])[1],
                                              self.label(d["kind"], d["key"], d["new"])[1]) for d in diff)
        if diff:
            ans = f"다음과 같이 바꾸도록 제안합니다: {items}. 아래에서 적용을 눌러 주세요."
            if run:
                ans += " 적용하면 바로 시뮬레이션을 실행합니다."
        else:
            ans = "지금 설정 그대로 시뮬레이션을 실행할까요? 아래에서 실행을 눌러 주세요."
        ans += "".join(f"\n\nℹ️ {n}" for n in notes)
        return {"ok": True, "changes": items or "변경 없음", "run": run, "notes": notes, "answer": ans}

    def get_setting(self, query=None, **_):
        txt = assistant.get_value_text(self.wt, str(query or ""), self.params, self.policies)
        if not txt:
            return {"error": f"'{query}'에 해당하는 설정 항목을 찾지 못했습니다. 파라미터 key나 의사결정 이름으로 다시 찾아 주세요."}
        return {"ok": True, "answer": "현재 " + txt}

    def get_last_result(self, query=None, **_):
        if not self.last_kpi:
            return {"ok": True, "answer": "아직 시뮬레이션 결과가 없습니다. 시뮬레이션(Heuristic) 페이지에서 실행하거나 "
                                          "'…하고 돌려줘'라고 말씀해 주세요."}
        from .summary import kpi_lines
        return {"ok": True, "answer": "마지막 시뮬레이션 결과입니다.\n\n"
                                      + kpi_lines(self.last_kpi, f"{self.question or ''} {query or ''}")}

    def call(self, name, args):
        fn = {"change_settings": self.change_settings, "get_setting": self.get_setting,
              "get_last_result": self.get_last_result,
              "run_experiments": self.run_experiments, "get_run_details": self.get_run_details,
              "propose_settings": self.propose_settings, "run_optimization": self.run_optimization,
              "run_static_plan": self.run_static_plan}.get(name)
        if fn is None:
            return {"error": f"'{name}'라는 도구는 없습니다. 쓸 수 있는 도구: {', '.join(TOOL_NAMES)}"}
        try:
            return fn(**(args if isinstance(args, dict) else {}))
        except Exception as e:  # 도구 오류도 LLM에 돌려줘 스스로 고치게 함
            return {"error": f"도구 실행 오류: {e}"}


def _opt_summary(rb: dict, ro: dict, delta: dict) -> str:
    """규칙 vs Gurobi 결과를 코드가 문장으로 요약하고 판정한다(작은 LLM이 표의 숫자를 잘못 읽는 일을 막음)."""
    def part(col, unit):
        return f"{col.split('(')[0]} {rb.get(col)}→{ro.get(col)}{unit} ({delta.get(col, 0):+.1f}%)"
    thr, cyc = delta.get("처리량(주문/h)", 0.0), delta.get("평균 사이클(분)", 0.0)
    if thr >= 1:
        verdict = "Gurobi가 처리량이 더 높습니다"
    elif thr <= -1:
        verdict = "Gurobi가 처리량이 더 낮습니다"
    elif cyc <= -5:
        verdict = "처리량은 비슷하고 Gurobi의 평균 사이클 타임이 더 짧습니다"
    elif cyc >= 5:
        verdict = "처리량은 비슷하고 Gurobi의 평균 사이클 타임이 더 깁니다"
    else:
        verdict = "규칙과 Gurobi의 차이가 거의 없습니다"
    if abs(thr) >= 1 and abs(cyc) >= 5 and (thr > 0) == (cyc > 0):   # 처리량과 사이클이 엇갈림
        verdict += f"(단, 평균 사이클 타임은 {abs(cyc):g}% {'깁니다' if cyc > 0 else '짧습니다'})"
    return (f"판정: {verdict}. " + ", ".join([part("처리량(주문/h)", "주문/h"), part("평균 사이클(분)", "분"),
                                              part("종료 시 대기 주문", "건")])
            + ". 시드 1개 결과라 ±2% 안팎의 차이는 우연일 수 있습니다.")


def _solver_summary(res) -> list[dict]:
    """솔버 실행 기록(sim.solver_stats) 요약. 휴리스틱 대체 횟수는 sim 경고 대신 이 기록에서 센다
    (경고는 같은 문장을 한 번만 남겨 횟수를 셀 수 없음)."""
    out = []
    for s in res.get("solver_stats") or []:
        out.append({"모델": s["모델"], "호출 횟수": int(s["풀이 횟수"]),
                    "평균 풀이 시간(ms)": round(float(s["평균 풀이 시간 (ms)"]), 1),
                    "최대 풀이 시간(ms)": round(float(s.get("최대 풀이 시간 (ms)", 0)), 1),
                    "최대 변수 수": int(s["최대 변수 수"]), "시간 제한 도달": int(s["시간 제한 도달"]),
                    "휴리스틱 대체": int(s["실패(대체 정책 사용)"])})
    return out


# ----------------------------------------------------------------------------- 에이전트 루프
def _args(raw):
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return {}
    return raw or {}


def _clean(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def run_agent(wt, question: str, params: dict, policies: dict, model: str = DEFAULT_MODEL,
              history: list | None = None, on_event=None, max_steps: int = MAX_STEPS,
              last_kpi: dict | None = None) -> dict:
    """질문 하나를 처리한다.

    history: 이전 대화 [(질문, 답변), ...] (도구 결과는 넣지 않음)
    on_event(ev): 단계마다 호출 (화면에 진행 상황 표시용). ev = {"type": "llm"|"tool"|"answer", ...}
    last_kpi: 콘솔에서 마지막으로 실행한 시뮬레이션 KPI (get_last_result용, 없으면 None)
    돌려주는 값: answer, events, runs(이름→KPI 행), proposal, proposal_text, run(적용 후 실행 여부), fast_path,
               llm_calls, llm_time, sim_count, sim_time, total_time
    """
    t0 = time.time()
    box = Toolbox(wt, params, policies, question, last_kpi)
    if on_event:   # 실험 하나를 돌릴 때마다 화면에 진행 상황만 알림 (events 기록에는 넣지 않음)
        box.on_progress = lambda i, n, name: on_event({"type": "progress", "i": i, "n": n, "name": name})
    msgs = [{"role": "system", "content": system_prompt(wt, params, policies)}]
    for q, a in (history or [])[-3:]:
        msgs += [{"role": "user", "content": q},
                 {"role": "assistant", "content": json.dumps({"thought": "", "tool": "answer", "args": {"text": a}},
                                                             ensure_ascii=False)}]
    msgs.append({"role": "user", "content": question})
    events, llm_calls, llm_time, answer = [], 0, 0.0, ""

    def emit(ev):
        events.append(ev)
        if on_event:
            on_event(ev)

    seen, force_final, fast = set(), False, False
    for step in range(max_steps + 1):
        final_round = step == max_steps or force_final
        if final_round:
            msgs.append({"role": "user", "content": "도구는 더 쓰지 말고, 지금까지의 결과만으로 answer를 해 주세요."})
        t = time.time()
        out = chat_llm(msgs, step_schema(wt, final_round), model)
        llm_calls += 1
        llm_time += time.time() - t
        tool, args, thought = out.get("tool", "answer"), _args(out.get("args")), str(out.get("thought", "")).strip()
        emit({"type": "llm", "step": step + 1, "secs": time.time() - t, "thought": thought, "tool": tool})
        if tool == "answer" or final_round:
            answer = _clean(str(args.get("text", "")))
            break
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
        # 같은 도구를 같은 인자로 다시 부르면(작은 모델의 반복 루프) 실행하지 않고 바로 답하게 함
        sig = json.dumps([tool, args], sort_keys=True, ensure_ascii=False, default=str)
        if sig in seen:
            emit({"type": "repeat", "name": tool})
            force_final = True
            continue
        seen.add(sig)
        t = time.time()
        result = box.call(tool, args)
        emit({"type": "tool", "name": tool, "args": args, "result": result, "secs": time.time() - t, "thought": thought})
        # 빠른 경로: 첫 단계가 빠른 응답 도구이고 결과가 정상이면 코드가 만든 문장으로 끝냄 (LLM 1회)
        if step == 0 and tool in FAST_TOOLS and isinstance(result, dict) and not result.get("error") and result.get("answer"):
            answer, fast = result["answer"], True
            break
        msgs.append({"role": "user", "content": f"[도구 결과: {tool}]\n" + json.dumps(result, ensure_ascii=False, default=str)
                     + "\n이 결과로 답할 수 있으면 tool을 \"answer\"로 하세요. 같은 도구를 같은 값으로 다시 부르지 마세요."})
    if not answer:
        answer = "답변을 만들지 못했습니다. 질문을 조금 더 구체적으로 다시 해 주세요."
    emit({"type": "answer", "text": answer})
    return {"answer": answer, "events": events, "runs": {n: r["row"] for n, r in box.runs.items()},
            "proposal": box.proposal, "proposal_text": _proposal_text(box),
            "run": bool((box.proposal or {}).get("run")), "fast_path": fast, "llm_calls": llm_calls,
            "llm_time": llm_time, "sim_count": box.sim_count, "sim_time": box.sim_time, "total_time": time.time() - t0}


def response_mode(events: list) -> str:
    """화면에 붙일 처리 방식 이름. 분석 도구를 하나라도 썼으면 '실험 분석', 아니면 '빠른 응답'
    (설정 변경 제안·값 조회·마지막 결과·인사처럼 시뮬레이션을 새로 돌리지 않은 경우)."""
    used = {ev.get("name") for ev in events or [] if ev.get("type") == "tool"}
    used |= {ev.get("tool") for ev in events or [] if ev.get("type") == "llm"}
    return MODE_ANALYSIS if used & ANALYSIS_TOOLS else MODE_FAST


def _proposal_text(box: Toolbox) -> list[dict]:
    if not box.proposal:
        return []
    out = []
    for d in box.proposal["changes"]:
        label, new = box.label(d["kind"], d["key"], d["new"])
        _, old = box.label(d["kind"], d["key"], d["old"])
        out.append(dict(d, label=label, old_d=old, new_d=new))
    return out


def tool_title(ev: dict) -> str:
    """화면용 한 줄 설명."""
    name, args = ev["name"], ev.get("args", {})
    if name == "run_experiments":
        rows = (ev.get("result") or {}).get("results", [])
        return f"🧪 실험 실행 ({len(rows)}개): " + " · ".join(r["실험"] for r in rows)
    if name == "get_run_details":
        return f"🔍 세부 결과 보기: {args.get('name', '?')}"
    if name == "run_optimization":
        labels = {"pod_selection": "Pod 선택", "robot_assignment": "로봇 배정"}
        decs = args.get("decisions") or []
        decs = decs if isinstance(decs, list) else [decs]
        return "🎯 Gurobi 최적화 시뮬레이션: " + " + ".join(labels.get(d, str(d)) for d in decs)
    if name == "run_static_plan":
        r = ev.get("result") or {}
        size = f" (주문 {r['주문 수']}건, AMR {r['AMR 수']}대)" if "주문 수" in r else ""
        return "📐 정적 계획: 휴리스틱 vs 최적해" + size
    if name == "propose_settings":
        return "📝 설정 변경 제안 (실험 근거)"
    if name == "change_settings":
        r = ev.get("result") or {}
        return "⚙️ 설정 변경 " + ("— 되묻기" if r.get("clarify") else f"제안: {r.get('changes', '')}"
                                 + (" · 적용 후 실행" if r.get("run") else ""))
    if name == "get_setting":
        return f"🔎 설정 값 조회: {args.get('query', '')}"
    if name == "get_last_result":
        return "📊 마지막 시뮬레이션 결과 조회"
    return f"🔧 {name}"


# ----------------------------------------------------------------------------- 결과 AI 해설 (시나리오 보기)
# 시험해 보니 4b 모델은 '다음에 해 볼 것'을 직접 쓰면 AMR이 병목인데 AMR을 줄이라고 하거나, 없는 선택지
# ('정기적 간격')·근거 없는 개선률('10% 향상')을 지어냈다. 그래서 판정과 다음 실험은 코드가 정하고(next_experiments),
# LLM은 숫자를 읽어 요약·근거 문장만 쓴다. 처리율도 설정값(시간당 주문량)으로 다시 나누는 일이 있어
# 실제 도착률을 사실 묶음에 함께 넣는다.
EXPLAIN_CORE = ["n_robots", "n_stations", "station_capacity", "orders_per_hour", "mean_lines", "demand_skew",
                "arrival_mode", "sim_minutes", "warmup_minutes"]
EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 250},
        "points": {"type": "array", "items": {"type": "string", "maxLength": 130}, "minItems": 2, "maxItems": 3},
    },
    "required": ["summary", "points"],
}
EXPLAIN_SYSTEM = (
    "너는 로봇 창고(RMFS) 시뮬레이션 결과를 학생에게 해설하는 물류 조교다. 한국어로만 쓴다.\n"
    "규칙\n"
    "1. 숫자는 JSON에 넘겨준 값만 그대로 인용한다. 새로 계산(나눗셈·비율·단위 변환·반올림 바꾸기)하지 않는다.\n"
    "2. KPI의 뜻과 좋은 방향은 'KPI 정의·좋은 방향'을 따른다. 가동률 85%는 병목 경고선이지 목표가 아니다"
    "(가동률이 85%보다 낮다고 나쁘다고 쓰지 않는다).\n"
    "3. 처리율은 이름을 구분해서 쓴다: '도착 대비 처리율'(실제 도착 기준)과 '설정 주문량 대비 처리량'은 다른 값이다.\n"
    "4. 병목·포화 판정은 코드가 정한 것이니 그대로 따르고, 그 이유를 KPI 숫자로 설명한다.\n"
    "5. 주문 도착 방식·시간당 주문량·수요 편중도 같은 '수요 조건'은 개선 수단으로 말하지 않는다.\n"
    "6. 개선 제안이나 결과 예측은 쓰지 않는다(다음 실험은 코드가 따로 제시한다).\n"
    "7. '규칙 기반과 비교'가 있으면 최적화가 무엇을 좋게/나쁘게 했는지 판정 열을 근거로 언급한다.\n"
    "출력 예(숫자는 반드시 이번 JSON의 값으로 바꿔 쓴다): {\"summary\": \"처리량은 512.3주문/시간이고 도착 대비 처리율 98.7%로 "
    "들어온 주문을 모두 처리했으며, 병목 없이 안정입니다.\", \"points\": [\"AMR 평균 가동률 61.2%, 스테이션 평균 가동률 48.9%로 "
    "둘 다 병목 경고선 85%보다 낮습니다.\", \"평균 주문 사이클 타임은 1.12분, P95는 2.40분입니다.\"]}")


def _num(v):
    if isinstance(v, float):
        return round(v, 2)
    return v if isinstance(v, (int, str, type(None))) else str(v)


def experiment_plan(wt, sim: dict, kind: str = "sim", compare: bool = False, multi: bool = False) -> list[dict]:
    """코드 판정(병목·포화)에 따른 다음 실험 후보 1~3개. LLM이 아니라 규칙으로 정하고 문장도 코드가 만든다.
    각 후보: {"text": 문장, "params": 바꿀 파라미터 {key: 값}, "policies": 바꿀 정책 {의사결정: 정책}}.
    params·policies가 있으면 화면의 [이 조건으로 실행]이 그 시나리오 설정 + 변경을 실행 탭에 넣는다."""
    from . import summary
    res, p = sim["res"], sim["params"]
    k = res["kpi"]
    bn, sat = summary.bottleneck(k), summary.saturation_detail(res, p)["label"]
    lab = {q.key: q.short_label for q in wt.params}
    out = []
    n = p.get("n_robots")

    def add(text, params=None, policies=None):
        out.append({"text": text, "params": params or {}, "policies": policies or {}})
    if bn == "AMR" and n:
        m = n + max(1, round(n * 0.3))
        add(f"{lab.get('n_robots', 'AMR 수')}를 {n}대 → {m}대로 늘려 다시 돌려 보고, "
            "처리율·사이클이 얼마나 좋아지는지 비교해 보세요.", {"n_robots": m})
    elif bn == "스테이션" and p.get("n_stations"):
        add(f"{lab.get('n_stations', '워크스테이션 수')}를 {p['n_stations']}개 → {p['n_stations'] + 1}개로 늘리거나 "
            f"{lab.get('station_capacity', '스테이션당 동시 처리 주문 수')}({p.get('station_capacity')})를 늘려 비교해 보세요. "
            "AMR을 늘리는 것보다 효과가 클 가능성이 있습니다.", {"n_stations": p["n_stations"] + 1})
    elif bn == "여유" and n and n > 1 and sat == "안정":
        m = max(1, round(n * 0.7))
        add(f"AMR·스테이션 모두 여유가 있습니다. {lab.get('n_robots', 'AMR 수')}를 {n}대 → {m}대로 "
            "줄여도 처리율이 유지되는지 확인해 보세요 (두 시나리오를 체크하고 '비교하기'로 보면 편합니다).", {"n_robots": m})
    if sat != "안정" and bn == "여유":
        add("가동률은 여유인데 대기 주문이 쌓입니다. 경로 정책(충돌·대기)이나 주문 릴리즈 정책을 바꿔 비교해 보세요.")
    if kind == "opt":
        if not compare:
            add("같은 조건의 규칙 기반 결과와 비교해야 최적화 효과를 알 수 있습니다. 아래 '같은 설정으로 규칙 기반 실행'을 눌러 보세요.")
        elif not multi:
            add("한 번 실행한 비교라 난수 영향이 있습니다. 시뮬레이션(Gurobi) 페이지 ③ 실행의 반복 횟수 (시드 수)를 2 이상으로 해서 차이가 유지되는지 확인해 보세요.")
    else:
        add("같은 설정에서 의사결정 정책 하나(예: Pod 선택, 로봇 배정)만 바꿔 시나리오를 하나 더 만들고 KPI를 비교해 보세요.")
    return out[:3]


def next_experiments(wt, sim: dict, kind: str = "sim", compare: bool = False, multi: bool = False) -> list[str]:
    """experiment_plan의 문장만."""
    return [x["text"] for x in experiment_plan(wt, sim, kind, compare, multi)]


# ----------------------------------------------------------------------------- 숫자 검증
# LLM 문장의 숫자가 넘겨준 값(사실 묶음)에 없으면 화면에 '⚠ 확인 필요'를 붙인다 (새로 계산한 숫자·지어낸 숫자 잡기)
_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")


def allowed_numbers(obj) -> list[float]:
    """사실 묶음(JSON)에 들어 있는 모든 숫자 (값·문자열 속 숫자·키 속 숫자)."""
    out = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            if x == x:
                out.append(float(x))
        elif isinstance(x, str):
            out.extend(float(m.replace(",", "")) for m in _NUM.findall(x))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(obj)
    return out


def unverified_numbers(text: str, allowed: list[float]) -> list[str]:
    """문장 속 숫자 중 허용 목록에 없는 것 (작은따옴표로 감싼 시나리오 이름 속 숫자와 0~3은 셈하지 않음).
    반올림 차이는 허용: |차이| ≤ 0.051 또는 상대 0.6% 이내, 부호만 다른 차이(%)도 허용."""
    body = re.sub(r"'[^']*'", " ", text or "")
    bad = []
    for m in _NUM.findall(body):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if abs(v) <= 3 and v == int(v):
            continue
        if not any(abs(abs(v) - abs(a)) <= max(0.051, 0.006 * abs(a)) for a in allowed):
            bad.append(m)
    return bad


def explain_facts(wt, sim: dict, kind: str = "sim", compare_rows: list | None = None) -> dict:
    """LLM에 넘길 사실 묶음: 핵심·바꾼 설정, 정책, KPI, 코드 판정(실제 도착률 포함), 솔버 요약, (최적화면) 규칙 기반 비교."""
    from . import summary
    res, p, pol = sim["res"], sim["params"], sim["policies"]
    sd = summary.saturation_detail(res, p)
    defaults = {q.key: q.default for q in wt.params}
    labels = {q.key: q for q in wt.params}
    shown = [k for k in EXPLAIN_CORE if k in p] + [k for k in p if k not in EXPLAIN_CORE and k in labels
                                                   and p[k] != defaults.get(k)]
    setting = {}
    for k in shown:
        q = labels[k]
        setting[q.label] = q.options.get(p[k], p[k]) if q.options else _num(p[k])
    arr = summary.arrival_rate(res, p)
    nom = summary.nominal_ratio(res["kpi"], p)
    facts = {
        "종류": "Gurobi 최적화 시뮬레이션" if kind == "opt" else "규칙(휴리스틱) 시뮬레이션",
        "설정(핵심 + 기본값에서 바꾼 것)": setting,
        "의사결정 정책": {d.label: d.policies[pol[dk]].label for dk, d in wt.decisions.items() if pol.get(dk) in d.policies},
        "KPI (워밍업 이후 구간)": {k: _num(v) for k, v in res["kpi"].items()},
        "KPI 정의·좋은 방향": {k: summary.kpi_help(k) for k in res["kpi"] if k in summary.KPI_INFO},
        "코드 판정": {"실제 도착 (주문/시간, KPI 구간)": None if arr is None else round(arr, 1),
                    "도착 대비 처리율(%)": None if sd["ratio"] is None else round(sd["ratio"], 1),
                    "설정 주문량 대비 처리량(%)": None if nom is None else round(nom, 1),
                    "포화 판정": sd["label"], "판정 이유": sd["reason"], "병목": summary.bottleneck(res["kpi"]),
                    "기준": f"병목 = 평균 가동률 {summary.BUSY:g}% 이상인 자원, 안정 = 처리율 {summary.RATIO_STABLE:g}% 이상이고 "
                          f"대기 주문 증가 조짐 없음, 포화 = 처리율 {summary.RATIO_SATURATED:g}% 미만 또는 대기 주문 계속 증가"},
    }
    ss = summary.solver_summary(res.get("solver_stats"))
    if ss:
        facts["솔버 요약"] = {k: _num(v) for k, v in ss.items()}
    if compare_rows:
        facts["규칙 기반과 비교"] = compare_rows
    if res.get("warnings"):
        facts["경고"] = list(res["warnings"])[:3]
    return facts


def explain_result(wt, sim: dict, kind: str = "sim", compare_rows: list | None = None, multi: bool = False,
                   model: str = DEFAULT_MODEL, url: str = DEFAULT_URL) -> dict:
    """시나리오 결과 AI 해설 (LLM 1회). 판정·다음 실험은 코드, 요약·근거 문장은 LLM.
    반환: {"summary", "points", "ideas", "model", "secs"}. Ollama 오류면 RuntimeError."""
    facts = explain_facts(wt, sim, kind, compare_rows)
    msgs = [{"role": "system", "content": EXPLAIN_SYSTEM},
            {"role": "user", "content": "다음 시뮬레이션 결과를 해설해 줘.\n" + json.dumps(facts, ensure_ascii=False, default=str)}]
    t = time.time()
    out = chat_llm(msgs, EXPLAIN_SCHEMA, model, url)
    if _echoed(out) or _empty(out):   # 작은 모델이 지시문을 베끼거나 빈 문장을 내는 일이 있어 한 번 다시 부름
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
        msgs.append({"role": "user", "content": "지시문을 베끼거나 비워 두지 말고, 위 JSON의 실제 KPI 숫자로 결과를 해설한 문장을 써 줘."})
        out = chat_llm(msgs, EXPLAIN_SCHEMA, model, url)
    allowed = allowed_numbers(facts)
    points = [_clean(str(x)) for x in (out.get("points") or []) if str(x).strip() and not _echoed({"summary": str(x)})][:3]
    summ = _clean(str(out.get("summary", "")))
    if not summ or _echoed({"summary": summ}):    # 그래도 베끼면 코드가 만든 요약으로 대신
        from . import summary as _summary
        summ = _summary.headline(sim["res"], sim["params"]) + " (AI 문장 대신 코드 요약)"
    return {"summary": summ, "points": points,
            "checks": {"summary": unverified_numbers(summ, allowed), "points": [unverified_numbers(x, allowed) for x in points]},
            "ideas": experiment_plan(wt, sim, kind, bool(compare_rows), multi), "model": model, "secs": time.time() - t}


# ----------------------------------------------------------------------------- 두 시나리오 비교 AI 해설
PAIR_SYSTEM = (
    "너는 로봇 창고(RMFS) 시뮬레이션의 두 시나리오(기준 시나리오와 비교 시나리오)를 비교해 학생에게 설명하는 물류 조교다. "
    "한국어로만 쓴다.\n"
    "규칙\n"
    "1. 주어진 JSON의 설정 차이, KPI 비교표(판정 열 포함), 각 시나리오의 코드 판정만 근거로 쓴다. "
    "없는 숫자를 지어내거나 새로 계산하지 않고, 차이(%)와 판정은 표의 값을 그대로 인용한다.\n"
    "2. 판정(좋아짐·나빠짐·같음·차이 불분명)과 병목·포화 판정은 코드가 정한 것이니 그대로 따른다.\n"
    "3. 시나리오는 작은따옴표로 감싼 이름으로 부른다.\n"
    "4. 개선 제안이나 결과 예측은 쓰지 않는다.\n"
    "출력 JSON: summary에는 비교 시나리오가 기준 시나리오보다 전체적으로 어떤지 한두 문장, "
    "points에는 그 근거 문장 두세 개(표의 숫자를 넣고, 설정 차이가 가동률·병목 변화로 어떻게 이어졌는지).\n"
    "출력 예: {\"summary\": \"'AMR 8대'는 '기준'보다 처리량이 3.5% 줄고 평균 사이클이 192.4% 늘어 전체적으로 나빠졌습니다.\", "
    "\"points\": [\"AMR 수가 15대에서 8대로 줄어 AMR 평균 가동률이 57.1%에서 94.7%로 올랐습니다.\", "
    "\"평균 주문 사이클 타임이 0.64분에서 1.87분으로 늘어 판정은 나빠짐입니다.\"]}\n"
    "병목을 말할 때는 JSON의 '병목 변화' 문장을, summary의 좋고 나쁨은 '전체 판정' 문장을 그대로 따른다. "
    "판정이 '—'인 KPI(가동률 등)는 방향이 없는 지표라 좋아졌다·나빠졌다고 쓰지 않는다.\n"
    "추가 규칙: 숫자는 넘겨준 값만 그대로 인용하고 새로 계산하지 않는다. 판정이 '같음'인 KPI를 개선·악화라고 쓰지 않는다. "
    "'솔버 비용'(의사결정 계산시간)은 운영 지연이 아니라 계산 비용이므로, 말할 때는 시간 제한 대비로만 말한다.")
DIRECTED = {"좋아짐", "나빠짐", "같음", "차이 불분명"}


def overall_verdict(qa: str, qb: str, kpi_rows: list) -> str:
    """방향 있는 KPI 판정 개수로 만든 전체 판정 문장 (가동률처럼 '—'인 KPI는 세지 않음)."""
    v = [r.get("판정") for r in kpi_rows]
    good, bad, same = v.count("좋아짐"), v.count("나빠짐"), v.count("같음") + v.count("차이 불분명")
    better = [r["KPI"] for r in kpi_rows if r.get("판정") == "좋아짐"]
    worse = [r["KPI"] for r in kpi_rows if r.get("판정") == "나빠짐"]
    if good and not bad:
        head = f"{qb}가 {qa}보다 좋아졌습니다"
    elif bad and not good:
        head = f"{qb}가 {qa}보다 나빠졌습니다"
    elif good and bad:
        head = f"{qb}는 {qa}보다 좋아진 것과 나빠진 것이 섞여 있습니다"
    else:
        head = f"{qb}와 {qa}는 거의 같습니다"
    tail = (f" (좋아짐 {good}개: {', '.join(better) or '없음'} / 나빠짐 {bad}개: {', '.join(worse) or '없음'} / "
            f"같음·불분명 {same}개)")
    return head + tail


def _bottleneck_change(qa: str, qb: str, ba, bb) -> str:
    """코드 판정으로 만든 병목 변화 문장 (LLM이 그대로 따름)."""
    word = lambda b: "병목 없음(여유)" if b == "여유" else f"병목 = {b}"
    if ba == bb:
        return f"두 시나리오 모두 {word(bb)}로 같습니다."
    return f"{qa}는 {word(ba)}, {qb}는 {word(bb)}입니다."


def _wrong_bottleneck(text: str, bn) -> bool:
    """'병목이 AMR이/가 되었다'처럼 비교 시나리오의 병목을 코드 판정과 다르게 말하면 True."""
    m = re.search(r"병목(?:이|은|는)?\s*'?(AMR|스테이션)", text)
    return bool(m) and m.group(1) != bn


PAIR_SCHEMA = {   # 빈 문장("")을 막으려고 최소 길이를 둠 (EXPLAIN_SCHEMA와 같은 모양)
    "type": "object",
    "properties": {
        "summary": {"type": "string", "minLength": 15, "maxLength": 250},
        "points": {"type": "array", "items": {"type": "string", "minLength": 10, "maxLength": 130},
                   "minItems": 2, "maxItems": 3},
    },
    "required": ["summary", "points"],
}


def _empty(out: dict) -> bool:
    return not str(out.get("summary", "")).strip() or not any(str(x).strip() for x in (out.get("points") or []))


ECHO_MARKS = ("1~2문장", "한두 문장", "두세 개", "근거 2~3개", "2~3개", "어떻게 이어지는지", "어떤지",
              "JSON의 숫자", "한 문장", "출력 예")


def _echoed(out: dict) -> bool:
    """응답이 지시문을 베낀 것인지 (요약·근거에 지시문 표현이 들어 있으면)."""
    text = " ".join([str(out.get("summary", ""))] + [str(x) for x in (out.get("points") or [])])
    return any(m in text for m in ECHO_MARKS)


def pair_plan(name_a: str, name_b: str, kpi_rows: list, diff_rows: list, judge_a: dict, judge_b: dict,
              demand_limited: bool = False, example_fix: dict | None = None, load_up: dict | None = None) -> list[dict]:
    """두 시나리오 비교 결과(코드 판정)로 정한 다음 실험 후보 1~3개 (문장도 코드가 만듦).
    kpi_rows는 성과 KPI만 넘긴다(솔버 비용 제외 → 트레이드오프 판단에 안 들어감).
    demand_limited: 처리량이 '같음'이고 두 시나리오 모두 도착 대비 처리율 ≈ 100%(수요 제한 상태)
    example_fix: 기준 시나리오에 [예제] 정책이 있으면 {의사결정: 바꿀 규칙 정책} (기준을 규칙 정책으로 바꿔 보라는 후보)
    load_up: 부하를 높일 파라미터 변경 {key: 값} (수요 제한일 때 [이 조건으로 실행]이 비교 시나리오에 넣을 값)
    각 후보: {"text", "params", "policies", "target": 'a'(기준)|'b'(비교)|None}"""
    v = [r.get("판정") for r in kpi_rows if r.get("판정") in DIRECTED]
    good, bad = v.count("좋아짐"), v.count("나빠짐")
    out = []

    def add(text, params=None, policies=None, target=None):
        out.append({"text": text, "params": params or {}, "policies": policies or {}, "target": target})
    if example_fix:
        add(f"기준 '{name_a}'가 예제(무작위) 정책입니다. 규칙 기반 정책을 기준으로 비교해 보세요.", policies=example_fix, target="a")
    if not diff_rows:
        add("두 시나리오의 설정이 같아 차이는 난수(시드) 때문일 수 있습니다. 시드만 바꿔 여러 번 돌려 차이의 크기를 확인해 보세요.")
    elif len(diff_rows) > 1:
        add(f"설정이 {len(diff_rows)}개 다르게 바뀌어 어떤 변경이 효과를 냈는지 구분하기 어렵습니다. "
            "한 번에 하나씩만 바꾼 시나리오를 만들어 비교해 보세요.")
    if demand_limited:
        add("두 시나리오 모두 주문을 다 처리하는 여유 상태라 처리량 차이가 나타나지 않습니다. "
            "주문량을 늘리거나 AMR 수를 줄여 부하를 높여서 비교해 보세요.", params=load_up, target="b")
    if judge_b.get("포화 판정") in ("포화", "포화 의심") and judge_a.get("포화 판정") == "안정":
        bn = judge_b.get("병목")
        add(f"'{name_b}'는 {judge_b['포화 판정']}입니다. "
            + (f"병목 자원({bn})을 늘린 시나리오를 만들어 다시 비교해 보세요." if bn in ("AMR", "스테이션")
               else "주문 릴리즈·경로 정책을 바꾼 시나리오를 만들어 다시 비교해 보세요."))
    elif judge_a.get("포화 판정") in ("포화", "포화 의심") and judge_b.get("포화 판정") == "안정":
        add(f"'{name_b}'에서 포화가 풀렸습니다. 같은 효과를 더 적은 자원으로 낼 수 있는지(값을 조금 줄여) 확인해 보세요.")
    if good and not bad:
        add(f"'{name_b}'가 더 좋습니다. 시드(seed)를 바꿔 한 번 더 돌려 같은 결과가 나오는지 확인해 보세요.")
    elif bad and not good:
        add(f"'{name_b}'의 변경은 효과가 없거나 역효과입니다. 다른 값이나 다른 정책으로 시도해 보세요.")
    elif good and bad:
        add("좋아진 성과 KPI와 나빠진 성과 KPI가 섞여 있습니다(트레이드오프). 처리량·사이클 중 무엇이 더 중요한지 정하고 판단해 보세요.")
    return out[:3]


def pair_next_experiments(name_a: str, name_b: str, kpi_rows: list, diff_rows: list,
                          judge_a: dict, judge_b: dict, **kw) -> list[str]:
    """pair_plan의 문장만."""
    return [x["text"] for x in pair_plan(name_a, name_b, kpi_rows, diff_rows, judge_a, judge_b, **kw)]


def explain_pair(name_a: str, name_b: str, kind_a: str, kind_b: str, diff_rows: list, kpi_rows: list,
                 judge_a: dict, judge_b: dict, model: str = DEFAULT_MODEL, url: str = DEFAULT_URL,
                 solver_cost: dict | None = None, **plan_kw) -> dict:
    """두 시나리오 비교 AI 해설 (LLM 1회). 판정·다음 실험은 코드, 요약·근거 문장은 LLM.
    반환: {"summary", "points", "ideas", "model", "secs"}. Ollama 오류면 RuntimeError."""
    kname = {"opt": "Gurobi 최적화 시뮬레이션", "sim": "규칙(휴리스틱) 시뮬레이션"}
    qa, qb = f"'{name_a}'", f"'{name_b}'"

    def named(rows):   # 표의 A·B 열 이름을 시나리오 이름으로 (모델이 'A·B'라고 쓰지 않게)
        return [{(qa if k == "A" else qb if k == "B" else k): v for k, v in r.items()} for r in rows]
    facts = {f"기준 시나리오 {qa}": {"종류": kname.get(kind_a, kind_a), "코드 판정": judge_a},
             f"비교 시나리오 {qb}": {"종류": kname.get(kind_b, kind_b), "코드 판정": judge_b},
             f"설정 차이 ({qa} → {qb})": named(diff_rows) or "없음 (설정이 같음)",
             f"KPI 비교 (판정은 {qb}가 {qa}보다)": named(kpi_rows),
             "병목 변화": _bottleneck_change(qa, qb, judge_a.get("병목"), judge_b.get("병목")),
             "전체 판정": overall_verdict(qa, qb, kpi_rows)}
    if solver_cost:    # 솔버 비용은 성과 KPI와 따로 (운영 지연이 아님)
        facts["솔버 비용 (시뮬레이션 시간에 반영 안 됨, 시간 제한 대비로만 말할 것)"] = solver_cost
    msgs = [{"role": "system", "content": PAIR_SYSTEM},
            {"role": "user", "content": "다음 두 시나리오를 비교해 설명해 줘.\n" + json.dumps(facts, ensure_ascii=False, default=str)}]
    t = time.time()
    out = chat_llm(msgs, PAIR_SCHEMA, model, url)
    if _echoed(out) or _empty(out):   # 작은 모델이 지시문을 베끼거나 빈 문장을 내는 일이 있어 한 번 다시 부름
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
        msgs.append({"role": "user", "content": "지시문을 베끼거나 비워 두지 말고, 위 JSON의 실제 숫자로 두 시나리오를 비교한 문장을 써 줘."})
        out = chat_llm(msgs, PAIR_SCHEMA, model, url)

    def names(x):      # 그래도 남은 'A'·'B'(영문 단어 일부가 아닌 것)는 시나리오 이름으로 바꿈
        x = re.sub(r"(?<![A-Za-z'])A(?![A-Za-z'])", qa, _clean(str(x)))
        return re.sub(r"(?<![A-Za-z'])B(?![A-Za-z'])", qb, x)
    bn = judge_b.get("병목")
    points = [names(x) for x in (out.get("points") or []) if str(x).strip()
              and not _wrong_bottleneck(str(x), bn)][:3]            # 코드 판정과 다른 병목 주장은 뺌
    summ = names(out.get("summary", ""))
    if _wrong_bottleneck(summ, bn):
        summ = re.sub(r"[^.]*병목[^.]*\.?", "", summ).strip() or summ
    if not summ.strip():    # 모델이 빈 답을 낸 경우: 코드가 만든 전체 판정 문장으로 대신
        summ = overall_verdict(qa, qb, kpi_rows) + "."
    allowed = allowed_numbers(facts)
    return {"summary": summ, "points": points,
            "checks": {"summary": unverified_numbers(summ, allowed), "points": [unverified_numbers(x, allowed) for x in points]},
            "ideas": pair_plan(name_a, name_b, kpi_rows, diff_rows, judge_a, judge_b, **plan_kw),
            "model": model, "secs": time.time() - t}
