"""수정 후 전체가 돌아가는지 확인하는 스모크 테스트.

실행:  python tests/smoke_test.py
- 엔진: 모든 의사결정의 모든 정책으로 짧은 시뮬레이션 실행, 정적 계획 실행
- 화면: Streamlit AppTest로 5개 페이지(사이드바 메뉴)를 오가며 실행 버튼을 눌러 예외가 없는지 확인
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wsim import WAREHOUSE_TYPES, default_params  # noqa: E402
from wsim.solver import gurobi_status  # noqa: E402

failed = []


def check(name, fn):
    t = time.time()
    try:
        info = fn()
        print(f"  OK   {name} ({time.time() - t:.1f}s){' — ' + info if info else ''}")
    except Exception as e:
        failed.append(name)
        print(f"  FAIL {name}: {type(e).__name__}: {e}")
        if os.environ.get("WSIM_TRACE"):
            import traceback; traceback.print_exc()


print(gurobi_status()["message"])
print("[엔진]")
for key, wt in WAREHOUSE_TYPES.items():
    if not wt.available:
        continue
    short = {"sim_minutes": 20, "warmup_minutes": 5}
    for dk, dec in wt.decisions.items():
        for name in dec.policies:
            def run(dk=dk, name=name):
                r = wt.api.run_simulation(short, {dk: name})
                thr = r["kpi"]["처리량 (주문/시간)"]
                assert thr == thr and thr > 0, "처리량이 0 또는 NaN"
                return f"처리량 {thr:.0f}/h" + (f", 경고 {len(r['warnings'])}건" if r["warnings"] else "")
            check(f"{key} {dk}={name}", run)

    def static():
        p = default_params(wt)
        res = wt.api.run_static(wt.api.build_layout(p), p, n_orders=8, n_robots=3, time_limit=10)
        m = res["milp"]
        return f"휴리스틱 {len(res['heuristics'])}개, Gurobi: {m.get('message') if m else '사용 안 함'}"
    check(f"{key} 정적 계획", static)

    # 선택형 파라미터(도착 방식, 라인 수·수량 분포 등)의 모든 값
    for prm in wt.params:
        for val in (prm.options or {}):
            if val == prm.default:
                continue
            def run_opt(prm=prm, val=val):
                r = wt.api.run_simulation(dict(short, **{prm.key: val}), {})
                thr = r["kpi"]["처리량 (주문/시간)"]
                assert thr == thr and thr > 0, "처리량이 0 또는 NaN"
                return f"처리량 {thr:.0f}/h"
            check(f"{key} {prm.key}={val}", run_opt)

    if key == "RMFS":
        def stress():
            # 붐비는 설정 + 기본값이 아닌 정책을 함께
            p = dict(sim_minutes=40, warmup_minutes=5, n_robots=25, orders_per_hour=700, arrival_mode="wave")
            pol = dict(order_release="periodic", path_planning="reservation",
                       multi_station="next_station", pod_return="turnover")
            r = wt.api.run_simulation(p, pol)
            k = r["kpi"]
            assert k["처리량 (주문/시간)"] > 0, k
            assert "회전율 가중 Pod 평균 거리(칸)" in r["samples"][-1], "Pod 거리 추이 기록 없음"
            html = wt.api.replay_html(r, 600, 1200)
            assert "/*__DATA__*/null" not in html
            return f"처리량 {k['처리량 (주문/시간)']:.0f}/h, 교착 해소 {k['교착 해소(예약 무시) 횟수']}회"
        check(f"{key} 예약 경로·다중 방문·회전율 반납 함께", stress)

        def reopt():
            # 솔버 설정: 시간 제한·MIP gap 적용, 재최적화 주기마다만 결정, 실제 모델 크기 기록
            pol = dict(pod_selection="gurobi_cover", robot_assignment="gurobi_assign")
            r = wt.api.run_simulation(dict(short, reopt_interval=30.0, solver_time_limit=1.0, solver_mip_gap=1.0), pol)
            assert r["kpi"]["처리량 (주문/시간)"] > 0
            est = wt.api.solver_size_estimate(default_params(wt), pol, r["layout"])
            assert len(est) == 2, est
            if not gurobi_status()["available"]:
                return "Gurobi 없음 → 휴리스틱으로 대체 확인"
            st = {x["모델"]: x for x in r["solver_stats"]}
            assert all(x["풀이 횟수"] > 0 for x in st.values()) and len(st) == 2, st
            return ", ".join(f"{k} {x['풀이 횟수']}회·최대 변수 {x['최대 변수 수']}" for k, x in st.items())
        check(f"{key} 솔버 설정·재최적화 주기", reopt)

    if hasattr(wt.api, "replay_html"):
        def replay():
            r = wt.api.run_simulation(short, {})
            html = wt.api.replay_html(r, 120, 900)
            assert "/*__DATA__*/null" not in html, "재생 데이터가 HTML에 들어가지 않음"
            return f"AMR 구간 {len(r['segs'])}개, HTML {len(html) // 1024} KB"
        check(f"{key} 움직임 재생", replay)

    if hasattr(wt.api, "replay_html_3d"):
        def replay3d():
            r = wt.api.run_simulation(short, {})
            html = wt.api.replay_html_3d(r, 120, 900)
            assert isinstance(html, str) and "/*__DATA__*/null" not in html, "재생 데이터가 3D HTML에 들어가지 않음"
            assert "importmap" in html and "three@" in html and "3D 라이브러리를 불러오지 못했습니다" in html
            assert '"cellSize":' in html
            lh = wt.api.layout_html_3d(r["layout"])           # 레이아웃 탭 3D (재생 없음)
            assert '"static":true' in lh and '"segs":[]' in lh and "/*__DATA__*/null" not in lh
            return f"재생 HTML {len(html) // 1024} KB, 레이아웃 HTML {len(lh) // 1024} KB"
        check(f"{key} 움직임 재생 3D", replay3d)

# AI 도우미: 실제 로컬 모델이 냈던 응답(틀린 것 포함)을 넣어 검사·보정 규칙을 확인. Ollama 없이 돈다
FAKE_LLM = {
    "AMR 3대 더 늘려줘": {"changes": [{"key": "n_robots", "op": "add", "value": 3}], "policies": [], "action": "none"},
    "주문량 시간당 1000건으로 올려": {"changes": [{"key": "orders_per_hour", "op": "add", "value": 1000}],
                             "policies": [], "action": "none"},
    "대기 버퍼 3으로 줄여": {"changes": [{"key": "station_buffer", "op": "add", "value": -3}], "policies": [], "action": "none"},
    "주문량 많이 올려줘": {"changes": [{"key": "orders_per_hour", "op": "add", "value": 100}], "policies": [], "action": "none"},
    "스테이션을 사방에 배치해줘": {"changes": [], "policies": [{"decision": "storage_assignment", "policy": "one"}],
                         "action": "none"},
    "스테이션 6개로 하고 돌려봐": {"changes": [{"key": "n_stations", "op": "set", "value": 6}],
                           "policies": [{"decision": "order_release", "policy": "fewest_lines"}], "action": "run"},
    "AMR 1000대로 늘려줘": {"changes": [{"key": "n_robots", "op": "set", "value": 1000}], "policies": [], "action": "none"},
    "처리량 얼마야?": {"changes": [], "policies": [], "action": "get_kpi", "query": ""},
}


def assistant_rules():
    from wsim import assistant
    from wsim.registry import default_policies
    wt = WAREHOUSE_TYPES["RMFS"]
    cur, pol = default_params(wt), default_policies(wt)
    want = {"AMR 3대 더 늘려줘": ({"n_robots": 18}, "none"),
            "주문량 시간당 1000건으로 올려": ({"orders_per_hour": 1000}, "none"),
            "대기 버퍼 3으로 줄여": ({"station_buffer": 3}, "none"),
            "주문량 많이 올려줘": ({}, "clarify"),
            "스테이션을 사방에 배치해줘": ({"station_layout": "four"}, "none"),
            "스테이션 6개로 하고 돌려봐": ({"n_stations": 6}, "run"),
            "AMR 1000대로 늘려줘": ({}, "none")}
    for text, (exp, act) in want.items():
        pr = assistant.interpret(wt, text, FAKE_LLM[text], cur, pol)
        got = {c["key"]: c["new"] for c in pr["changes"]}
        assert got == exp and pr["action"] == act, (text, pr)
    assert "n_robots" in assistant.system_prompt(wt, cur, pol)
    return f"문장 {len(want)}개 보정 확인"


check("AI 도우미 검사·보정 규칙", assistant_rules)


def summary_funcs():
    """결과 요약·판정(wsim/summary.py): 방향, 처리율, 병목, 포화 판정, 솔버 요약, 판정."""
    from wsim import summary as S
    from wsim.registry import default_policies
    assert S.direction("처리량 (주문/시간)") == "high" and S.direction("평균 주문 사이클 타임 (분)") == "low"
    assert S.direction("AMR 평균 가동률 (%)") is None and S.direction("도착 주문 수") is None
    assert S.throughput_ratio({"처리량 (주문/시간)": 380.0}, {"orders_per_hour": 400}) == 95.0   # 도착 기록 없으면 설정값
    assert S.bottleneck({"AMR 평균 가동률 (%)": 90, "스테이션 평균 가동률 (%)": 70}) == "AMR"
    assert S.bottleneck({"AMR 평균 가동률 (%)": 86, "스테이션 평균 가동률 (%)": 97}) == "스테이션"
    assert S.bottleneck({"AMR 평균 가동률 (%)": 60, "스테이션 평균 가동률 (%)": 84.9}) == "여유"
    assert S.solver_summary([]) is None and S.solver_summary(None) is None
    ss = S.solver_summary([{"풀이 횟수": 3, "평균 풀이 시간 (ms)": 2.0, "최대 풀이 시간 (ms)": 5.0, "시간 제한 도달": 1,
                            "실패(대체 정책 사용)": 2}, {"풀이 횟수": 1, "평균 풀이 시간 (ms)": 6.0, "최대 풀이 시간 (ms)": 6.0,
                                                    "시간 제한 도달": 0, "실패(대체 정책 사용)": 0}])
    assert ss["풀이 횟수"] == 4 and ss["평균 풀이 시간 (ms)"] == 3.0 and ss["최대 풀이 시간 (ms)"] == 6.0
    assert ss["시간 제한 도달 비율 (%)"] == 25.0 and ss["규칙 대체 횟수"] == 2
    assert S.judge("처리량 (주문/시간)", 100, 110) == "좋아짐" and S.judge("평균 주문 사이클 타임 (분)", 1.0, 1.2) == "나빠짐"
    assert S.judge("처리량 (주문/시간)", 100, 100.5) == "같음" and S.judge("AMR 평균 가동률 (%)", 50, 80) == "—"
    assert S.judge("처리량 (주문/시간)", 100, 105, spread=8) == "차이 불분명"
    # 포화 판정: 실제 시뮬레이션 (여유 → 안정, AMR 부족 → 포화, 웨이브 도중 종료도 안정)
    wt = WAREHOUSE_TYPES["RMFS"]
    pol = default_policies(wt)
    out = []
    for kw, want in [({}, "안정"), ({"orders_per_hour": 700}, "포화"),
                     ({"arrival_mode": "wave", "sim_minutes": 50}, "안정")]:
        p = dict(default_params(wt), **kw)
        r = wt.api.run_simulation(p, pol)
        got = S.saturation(r, p)
        assert got == want, (kw, got, S.saturation_detail(r, p)["reason"])
        out.append(got)
    p = default_params(wt)
    r = wt.api.run_simulation(p, pol)
    assert "도착 대비" in S.headline(r, p) and S.extras(r, p)[S.BOTTLENECK] == "여유"
    names = [n for n, _ in S.kpi_rows(r["kpi"], pol, S.extras(r, p))]
    assert names[:3] == [S.RATIO, S.SATURATION, S.BOTTLENECK] and "교착 해소(예약 무시) 횟수" not in names
    assert "교착 해소(예약 무시) 횟수" in [n for n, _ in S.kpi_rows(r["kpi"], dict(pol, path_planning="reservation"))]
    return "방향·처리율·병목·솔버 요약·판정 · 포화 판정 " + "/".join(out)


check("결과 요약·판정 (summary)", summary_funcs)

# 가짜 LLM 응답 순서: 실험 → 같은 실험 반복(멈춰야 함) → 답변 / 실험 → 제안 → 답변
AGENT_SCRIPT = [
    {"thought": "AMR 수를 바꿔 실험", "tool": "run_experiments", "args": {"experiments": [
        {"changes": [{"key": "n_robots", "value": 20}], "policies": []},
        {"changes": [], "policies": [{"decision": "robot_assignment", "policy": "hungarian"}]},
        {"changes": [{"key": "n_robots", "value": 1000}], "policies": []},
        {"changes": [], "policies": [{"decision": "pod_selection", "policy": "gurobi_cover"}]}]}},
    {"thought": "같은 실험 반복", "tool": "run_experiments", "args": {"experiments": [
        {"changes": [{"key": "n_robots", "value": 20}], "policies": []},
        {"changes": [], "policies": [{"decision": "robot_assignment", "policy": "hungarian"}]},
        {"changes": [{"key": "n_robots", "value": 1000}], "policies": []},
        {"changes": [], "policies": [{"decision": "pod_selection", "policy": "gurobi_cover"}]}]}},
    {"thought": "답변", "tool": "answer", "args": {"text": "AMR 20대가 낫습니다."}},
]
AGENT_SCRIPT2 = [
    {"thought": "실험", "tool": "run_experiments", "args": {"experiments": [
        {"changes": [{"key": "n_robots", "value": 20}], "policies": []}]}},
    {"thought": "세부", "tool": "get_run_details", "args": {"name": "AMR 수 20"}},
    {"thought": "제안", "tool": "propose_settings", "args": {"changes": [{"key": "n_robots", "value": 20}], "reason": "처리량 증가"}},
    {"thought": "답변", "tool": "answer", "args": {"text": "AMR 20대를 제안합니다."}},
]


def fake_chat(script):
    seq = iter(script)
    return lambda msgs, schema, *a, **k: next(seq)


def agent_loop():
    from wsim import agent
    from wsim.registry import default_policies
    wt = WAREHOUSE_TYPES["RMFS"]
    cur, pol = default_params(wt), default_policies(wt)
    orig = agent.chat_llm
    try:
        agent.chat_llm = fake_chat(AGENT_SCRIPT)
        prog = []   # 화면 진행 표시('시나리오 i/n 실행 중') 이벤트: 기록(events)에는 남지 않음
        r = agent.run_agent(wt, "AMR 늘리면?", cur, pol,
                            on_event=lambda ev: prog.append((ev["i"], ev["n"])) if ev["type"] == "progress" else None)
        assert prog and prog[0] == (1, prog[0][1]) and all(i <= n for i, n in prog), prog
        assert not any(e["type"] == "progress" for e in r["events"]) and agent.response_mode(r["events"]) == agent.MODE_ANALYSIS
        assert r["answer"] == "AMR 20대가 낫습니다." and r["llm_calls"] == 3, r
        assert set(r["runs"]) == {"현재 설정", "AMR 수 20", "로봇 배정 헝가리안 (최소 총거리)"}, list(r["runs"])
        assert any(e["type"] == "repeat" for e in r["events"]), "반복 호출을 멈추지 않음"
        errs = next(e for e in r["events"] if e["type"] == "tool")["result"]["errors"]
        assert any("범위" in e for e in errs) and any("Gurobi" in e for e in errs), errs   # 범위 밖·Gurobi 정책 거절
        assert r["sim_count"] == 3 and r["proposal"] is None
        agent.chat_llm = fake_chat(AGENT_SCRIPT2)
        r = agent.run_agent(wt, "추천해줘", cur, pol)
        assert r["proposal_text"][0]["key"] == "n_robots" and r["proposal_text"][0]["new"] == 20, r["proposal_text"]
        det = next(e for e in r["events"] if e.get("name") == "get_run_details")["result"]
        assert "스테이션별 가동률(%)" in det, det
    finally:
        agent.chat_llm = orig
    assert cur == default_params(wt), "에이전트가 설정 원본을 바꿈"
    assert "run_experiments" in agent.system_prompt(wt, cur, pol)
    return "실험·반복 멈춤·검사(범위·Gurobi)·세부 결과·제안"


check("도구 호출 에이전트 (가짜 LLM)", agent_loop)


def _cs(changes=(), policies=(), run=False):
    return {"thought": "설정 변경", "tool": "change_settings",
            "args": {"changes": list(changes), "policies": list(policies), "run": run}}


def agent_fast():
    """빠른 응답 도구(change_settings·get_setting·get_last_result)와 빠른 경로 (LLM 없이)."""
    from wsim import agent
    from wsim.registry import default_policies
    wt = WAREHOUSE_TYPES["RMFS"]
    cur, pol = default_params(wt), default_policies(wt)

    def box(q, last=None):
        return agent.Toolbox(wt, cur, pol, question=q, last_kpi=last)

    b = box("AMR 3대 더 늘려줘")                                       # 증감
    r = b.change_settings(changes=[{"key": "n_robots", "op": "add", "value": 3}])
    assert r.get("ok") and b.proposal["changes"][0]["new"] == 18 and not b.proposal["run"], (r, b.proposal)
    b = box("AMR 3대 더 늘려줘")                                       # 실제 qwen3:4b가 op를 빠뜨린 응답 (15 → 3이 되면 안 됨)
    b.change_settings(changes=[{"key": "n_robots", "value": 3}])
    assert b.proposal["changes"][0]["new"] == 18, b.proposal
    b = box("AMR 20대로 해줘")                                         # 목표값 (LLM이 add로 잘못 줘도 '로'를 보고 보정)
    b.change_settings(changes=[{"key": "n_robots", "op": "add", "value": 20}])
    assert b.proposal["changes"][0]["new"] == 20, b.proposal
    b = box("AMR 좀 늘려줘")                                           # 수량 없음 → 되묻기, 제안 없음
    r = b.change_settings(changes=[{"key": "n_robots", "op": "add", "value": 3}])
    assert r.get("clarify") and b.proposal is None, r
    r = box("AMR 좀 늘려줘").change_settings(changes=[])               # 값을 안 지어낸 경우도 되묻기
    assert r.get("clarify"), r
    b = box("AMR 1000대로 늘려줘")                                     # 범위 밖 → 거절(오류)
    r = b.change_settings(changes=[{"key": "n_robots", "op": "set", "value": 1000}])
    assert r.get("error") and b.proposal is None and "범위" in r["error"], r
    b = box("스테이션 6개로 하고 돌려봐")                               # 실행 플래그
    r = b.change_settings(changes=[{"key": "n_stations", "op": "set", "value": 6}], run=True)
    assert b.proposal["run"] and "바로 시뮬레이션" in r["answer"], r
    b = box("스테이션 6개로 해줘")                                     # '실행' 말이 없으면 run을 켜도 끔
    b.change_settings(changes=[{"key": "n_stations", "op": "set", "value": 6}], run=True)
    assert not b.proposal["run"]
    b = box("경로는 A*로 바꿔줘")                                      # 정책 변경
    b.change_settings(policies=[{"decision": "path_planning", "policy": "astar"}])
    assert b.proposal["changes"][0] == {**b.proposal["changes"][0], "kind": "policy", "new": "astar"}, b.proposal
    assert "15" in box("AMR 몇 대야?").get_setting(query="n_robots")["answer"]
    assert box("?").get_setting(query="없는항목").get("error")
    assert "아직 시뮬레이션 결과가 없습니다" in box("처리량 얼마야?").get_last_result()["answer"]
    kpi = wt.api.run_simulation(cur, pol)["kpi"]
    ans = box("처리량 얼마야?", kpi).get_last_result(query="처리량")["answer"]
    assert "처리량 (주문/시간)" in ans and "평균 주문 사이클" not in ans, ans
    assert cur == default_params(wt), "도구가 설정 원본을 바꿈"

    # 빠른 경로: 첫 단계가 빠른 응답 도구이고 결과가 정상이면 LLM 1회로 끝
    calls = []

    def counting(script):
        seq = iter(script)

        def f(msgs, schema, *a, **k):
            calls.append(1)
            return next(seq)
        return f

    orig = agent.chat_llm
    try:
        agent.chat_llm = counting([_cs([{"key": "n_robots", "op": "add", "value": 3}])])
        r = agent.run_agent(wt, "AMR 3대 더 늘려줘", cur, pol)
        assert r["fast_path"] and r["llm_calls"] == 1 and len(calls) == 1, r
        assert r["proposal_text"][0]["new_d"] == "18" and not r["run"], r["proposal_text"]
        calls.clear()
        agent.chat_llm = counting([{"thought": "", "tool": "get_last_result", "args": {"query": "처리량"}}])
        r = agent.run_agent(wt, "처리량 얼마야?", cur, pol, last_kpi=kpi)
        assert r["fast_path"] and len(calls) == 1 and "처리량" in r["answer"]
        calls.clear()                                                   # 오류면 빠른 경로 없이 LLM이 다음 단계
        agent.chat_llm = counting([_cs([{"key": "n_robots", "op": "set", "value": 1000}]),
                                   {"thought": "", "tool": "answer", "args": {"text": "AMR은 300대까지입니다."}}])
        r = agent.run_agent(wt, "AMR 1000대로 늘려줘", cur, pol)
        assert not r["fast_path"] and len(calls) == 2 and r["answer"] == "AMR은 300대까지입니다." and not r["proposal"], r
    finally:
        agent.chat_llm = orig
    assert "change_settings" in agent.system_prompt(wt, cur, pol)
    return "증감·목표값·되묻기·범위 거절·실행 플래그·정책·값 조회·마지막 결과 · 빠른 경로 LLM 1회"


check("에이전트 빠른 응답·빠른 경로 (LLM 없이)", agent_fast)


def agent_solver_tools():
    """LLM 없이 Toolbox의 솔버 도구를 직접 부름: 정상 결과 / Gurobi 없음 / 한도 초과 거절 / 호출 횟수 제한."""
    from wsim import agent
    from wsim.registry import default_policies
    from wsim.solver import gurobi_status
    wt = WAREHOUSE_TYPES["RMFS"]
    cur, pol = default_params(wt), default_policies(wt)
    gs = gurobi_status()
    box = agent.Toolbox(wt, cur, pol)
    if not gs["available"]:
        for r in (box.run_optimization(decisions=["pod_selection"]), box.run_static_plan()):
            assert "Gurobi를 쓸 수 없어" in r.get("error", ""), r
        assert box.solver_calls == 0 and box.sim_count == 0
        return "Gurobi 없음 → 두 도구 모두 오류 문장으로 거절"
    assert "decisions" in box.run_optimization(decisions=["없는결정"])["error"]
    r = box.run_optimization(decisions=["pod_selection", "robot_assignment"], solver_time_limit=99)
    assert "error" not in r, r
    assert [x["실험"] for x in r["results"]][0] == agent.BASE_NAME and len(r["results"]) == 2
    assert {s["모델"] for s in r["솔버 기록"]} == {"Pod 선택 (최적 커버)", "로봇 배정 (할당)"}, r["솔버 기록"]
    assert all(s["호출 횟수"] > 0 and s["최대 풀이 시간(ms)"] >= s["평균 풀이 시간(ms)"] for s in r["솔버 기록"])
    opt_name = r["results"][1]["실험"]
    assert box.runs[opt_name]["params"]["solver_time_limit"] == agent.DYN_TIME_MAX   # 시간 상한 적용
    assert "솔버 기록" in box.get_run_details(name=opt_name)
    # 질문에 재최적화 이야기가 없으면 LLM이 넣은 재최적화 주기는 무시
    qbox = agent.Toolbox(wt, cur, pol, question="Pod 선택을 Gurobi로 풀면 좋아질까?")
    q = qbox.run_optimization(decisions=["pod_selection"], reopt_interval=60)
    assert q.get("안내") and qbox.runs[q["results"][1]["실험"]]["params"]["reopt_interval"] == cur["reopt_interval"], q
    st = box.run_static_plan(n_orders=99, n_robots=99, time_limit=999)
    assert st["주문 수"] == agent.STATIC_ORDERS_MAX and st["AMR 수"] == agent.STATIC_ROBOTS_MAX, st
    assert st["시간 제한(초)"] == agent.STATIC_TIME_MAX and st.get("안내")
    assert "instance" not in str(st)
    if st["MILP"]["상태"] != "실패":
        g = st["최적성 gap(%) (최선 휴리스틱 − MILP) / MILP"]
        assert g is not None and g >= -0.01, st
    assert "2번까지" in box.run_static_plan()["error"]          # 질문 하나당 2회
    assert cur == default_params(wt), "솔버 도구가 설정 원본을 바꿈"
    msg = f"동적(Pod 선택+로봇 배정)·정적 gap {st['최적성 gap(%) (최선 휴리스틱 − MILP) / MILP'] if st['MILP']['상태'] != '실패' else '—'}%"
    if gs["restricted"]:
        big = agent.Toolbox(wt, dict(cur, n_stations=20, station_capacity=30, mean_lines=10), pol)
        e = big.run_optimization(decisions=["pod_selection"])["error"]
        assert "한도" in e and "n_stations" in e and big.solver_calls == 0 and big.sim_count == 0, e
        msg += " · 한도 초과 거절"
    return msg + " · 호출 횟수 제한"


check("에이전트 솔버 도구 (LLM 없이)", agent_solver_tools)


def explain_facts():
    """시나리오 AI 해설: LLM에 넘길 사실 묶음과 응답 정리 (가짜 LLM)."""
    from wsim import agent
    from wsim.registry import default_policies
    wt = WAREHOUSE_TYPES["RMFS"]
    p, pol = dict(default_params(wt), n_robots=20), default_policies(wt)
    sim = {"res": wt.api.run_simulation(p, pol), "params": p, "policies": pol}
    f = agent.explain_facts(wt, sim, "sim")
    st_ = f["설정(핵심 + 기본값에서 바꾼 것)"]
    assert st_["AMR 수"] == 20 if "AMR 수" in st_ else any(v == 20 for v in st_.values()), st_
    assert f["코드 판정"]["포화 판정"] in ("안정", "포화 의심", "포화") and "병목" in f["코드 판정"]
    assert "솔버 요약" not in f and "규칙 기반과 비교" not in f
    f2 = agent.explain_facts(wt, sim, "opt", [{"KPI": "처리량", "판정": "좋아짐"}])
    assert f2["규칙 기반과 비교"][0]["판정"] == "좋아짐" and "최적화" in f2["종류"]
    orig = agent.chat_llm
    try:
        agent.chat_llm = lambda msgs, schema, *a, **k: {"summary": "<think>x</think>안정적입니다.",
                                                        "points": ["a", "b", "c", "d"]}
        r = agent.explain_result(wt, sim)
    finally:
        agent.chat_llm = orig
    assert r["summary"] == "안정적입니다." and len(r["points"]) == 3 and 1 <= len(r["ideas"]) <= 3, r
    # 다음 실험은 코드가 판정으로 정함: AMR 병목이면 AMR을 늘리라고 (줄이라고 하지 않음)
    p6 = dict(default_params(wt), n_robots=6)
    s6 = {"res": wt.api.run_simulation(p6, pol), "params": p6, "policies": pol}
    ideas = agent.next_experiments(wt, s6)
    assert "6대 → 8대" in ideas[0], ideas
    assert any("규칙 기반 실행" in x for x in agent.next_experiments(wt, s6, "opt", compare=False))
    # 두 시나리오 비교: 다음 실험은 코드 판정으로
    rows = [{"KPI": "처리량", "판정": "좋아짐"}, {"KPI": "사이클", "판정": "좋아짐"}, {"KPI": "가동률", "판정": "—"}]
    ja, jb = {"포화 판정": "포화", "병목": "AMR"}, {"포화 판정": "안정", "병목": "여유"}
    ideas = agent.pair_next_experiments("A", "B", rows, [{"항목": "AMR 수"}], ja, jb)
    assert any("포화가 풀렸습니다" in x for x in ideas) and any("더 좋습니다" in x for x in ideas), ideas
    assert any("난수" in x for x in agent.pair_next_experiments("A", "B", rows, [], jb, jb))
    assert any("구분하기 어렵" in x for x in agent.pair_next_experiments("A", "B", rows, [{}, {}], jb, jb))
    try:
        agent.chat_llm = lambda msgs, schema, *a, **k: {"summary": "B가 낫습니다.", "points": ["x", "y"]}
        r2 = agent.explain_pair("A", "B", "sim", "sim", [{"항목": "AMR 수", "A": "15", "B": "20"}], rows, ja, jb)
    finally:
        agent.chat_llm = orig
    assert r2["summary"] == "'B'가 낫습니다." and r2["ideas"], r2    # 남은 A·B는 시나리오 이름(따옴표)으로
    calls = []
    try:   # 지시문을 베낀 응답이면 한 번 다시 부름
        def echo(msgs, schema, *a, **k):
            calls.append(1)
            return ({"summary": "B가 A보다 전체적으로 어떤지 1~2문장", "points": ["x", "y"]} if len(calls) == 1
                    else {"summary": "B가 낫습니다.", "points": ["x", "y"]})
        agent.chat_llm = echo
        r3 = agent.explain_pair("A", "B", "sim", "sim", [], rows, ja, jb)
    finally:
        agent.chat_llm = orig
    assert len(calls) == 2 and "1~2문장" not in r3["summary"], r3
    try:   # 코드 판정(B 병목 = 여유)과 다른 병목 주장은 뺌
        agent.chat_llm = lambda msgs, schema, *a, **k: {"summary": "B가 좋아졌습니다.",
                                                        "points": ["가동률이 떨어져 병목이 AMR가 되었습니다.", "사이클이 줄었습니다."]}
        r4 = agent.explain_pair("A", "B", "sim", "sim", [], rows, ja, jb)
    finally:
        agent.chat_llm = orig
    assert r4["points"] == ["사이클이 줄었습니다."], r4["points"]
    # 숫자 검증: 넘겨준 값에 없는 숫자(새로 계산·지어낸 숫자)는 '확인 필요'로 잡음
    try:
        thr = round(float(sim["res"]["kpi"]["처리량 (주문/시간)"]), 1)
        agent.chat_llm = lambda msgs, schema, *a, **k: {"summary": f"처리량은 {thr}주문/시간입니다.",
                                                        "points": ["설정 주문량 대비 93.7%입니다.", f"처리량 {thr}로 안정적입니다."]}
        r5 = agent.explain_result(wt, sim)
    finally:
        agent.chat_llm = orig
    assert r5["checks"]["summary"] == [] and r5["checks"]["points"][1] == [], r5["checks"]
    assert r5["checks"]["points"][0] == ["93.7"], r5["checks"]
    assert all(isinstance(x, dict) and "text" in x for x in r5["ideas"])        # 다음 실험: 코드가 만든 문장 + 변경 값
    assert "KPI 정의·좋은 방향" in agent.explain_facts(wt, sim) and "설정 주문량 대비 처리량(%)" in f["코드 판정"]
    plan = agent.experiment_plan(wt, {"res": dict(sim["res"], kpi=dict(sim["res"]["kpi"], **{"AMR 평균 가동률 (%)": 95.0})),
                                      "params": p, "policies": pol})
    assert plan[0]["params"] == {"n_robots": 26}, plan[0]                       # AMR 병목 → 20대 → 26대로 [이 조건으로 실행]
    # 두 시나리오 비교 다음 실험: 수요 제한 · 예제 기준 · 트레이드오프는 성과 KPI만
    same = [{"KPI": "처리량 (주문/시간)", "판정": "같음"}, {"KPI": "평균 주문 사이클 타임 (분)", "판정": "좋아짐"}]
    pp = agent.pair_plan("기준", "B", same, [{"항목": "Pod 선택"}], jb, jb, demand_limited=True,
                         example_fix={"pod_selection": "max_cover"}, load_up={"orders_per_hour": 600})
    assert "예제(무작위)" in pp[0]["text"] and pp[0]["policies"] == {"pod_selection": "max_cover"} and pp[0]["target"] == "a"
    assert any("여유 상태라 처리량 차이가 나타나지 않습니다" in x["text"] and x["params"] == {"orders_per_hour": 600} for x in pp)
    return f"사실 묶음 항목 {len(f)}개 · 응답 정리 · 두 시나리오 비교 해설 · 숫자 검증 · 다음 실험 규칙"


check("시나리오 AI 해설 (가짜 LLM)", explain_facts)

print("[화면]")


def go(at, page):
    """사이드바 메뉴로 페이지 이동 (앱의 go_page와 같은 길: '_goto' → st.switch_page)."""
    at.session_state["_goto"] = page
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["page"] == page, (page, at.session_state["page"])


def scn_pick(at, *names, action="보기"):
    """시나리오 비교 페이지: 이름을 체크(나머지는 해제)하고 [결과 보기 / 비교하기] 또는 [삭제]."""
    if at.session_state["page"] != "cmp":
        go(at, "cmp")
    for n, v in at.session_state["scenarios"]["RMFS"].items():
        at.checkbox(key=f"scn_ck_{v['id']}").set_value(n in names)
    at.run()
    at.button(key="scn_del_btn" if action == "삭제" else "scn_show_btn").click().run()
    assert not at.exception, at.exception


def ui():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    # 시나리오 보기의 AI 해설: 실제 LLM 대신 가짜 (비교표를 받았는지 문장에 표시)
    from wsim import agent as _ag, assistant as _as
    orig_explain, orig_pair, orig_lm = _ag.explain_result, _ag.explain_pair, _as.list_models
    _ag.explain_pair = lambda na, nb, *a, **k: {"summary": f"가짜 비교 해설 {na}↔{nb}", "points": ["근거"],
                                                "ideas": ["아이디어"], "model": "fake", "secs": 0.0}
    _ag.explain_result = lambda wt, sim, kind="sim", rows=None, **k: {
        "summary": f"가짜 해설 {kind}{' +비교' if rows else ''}", "points": ["근거1", "근거2"], "ideas": ["아이디어"],
        "model": "fake", "secs": 0.0}
    _as.list_models = lambda *a, **k: ["qwen3:4b"]
    at.run()
    assert not at.exception, at.exception
    # 앱 셸: 메인 탭 줄·큰 배너 없음, 사이드바 메뉴(작업 순서 4개 + 도구) + 얇은 페이지 헤더(상태 칩 3개)
    assert at.session_state["page"] == "wh" and not any(getattr(t, "key", None) == "main_tab" for t in at.tabs)
    md0 = " ".join(str(m.value) for m in at.markdown)
    assert ">최근 시나리오<" not in md0, "시나리오가 없는데 최근 시나리오가 보임"
    assert 'class="hero"' not in md0 and 'class="ph-title"' in md0 and 'class="ph-n">1<' in md0, "페이지 헤더(번호 배지)가 없음"
    assert "schip" not in md0, "헤더 상태 칩이 남아 있음"
    from wsim import about as _about
    assert _about.AUTHOR_NAME in md0 and _about.AUTHOR_AFFILIATION in md0 and "만든 사람: " + _about.author_line() in md0, "작성자 표기가 없음"
    assert "솔버 상태" not in md0 and "이산 사건 시뮬레이션" in md0, "사이드바 하단 정리가 안 됨"
    for pg in ["opt", "cmp", "chat", "wh"]:                        # 페이지를 옮겨도 예외 없음, 헤더 제목이 바뀜
        go(at, pg)
    go(at, "sim")
    at.button(key="ph_more").click().run()                         # 헤더 끝 'ⓘ 자세히' → 설명 펼침
    assert any("SimPy 이산 사건 시뮬레이션으로" in str(m.value) for m in at.markdown), "자세히 내용이 안 펼쳐짐"
    at.button(key="ph_more").click().run()
    # 실행 버튼은 시뮬레이션 페이지 '③ 실행'에 하나뿐(설정 요약 포함), 결과는 ④ 결과 카드와 시나리오 비교 페이지에서 봄
    assert [b.label for b in at.button if b.label.startswith("▶ 시뮬레이션")] == \
        ["▶ 시뮬레이션 실행 (AMR 15대 · 스테이션 4개 · 60분 · 시드 42 · 반복 1회)"], [b.label for b in at.button]
    from wsim.registry import default_policies as _dp
    _rmfs = WAREHOUSE_TYPES["RMFS"]
    _pol = _dp(_rmfs)
    _short = lambda dk: __import__("re").sub(r"\s*\([^)]*\)", "", _rmfs.decisions[dk].policies[_pol[dk]].label).strip()   # noqa: E731
    name1 = f"규칙 · AMR 15 · {_short('pod_selection')} · {_short('robot_assignment')}"      # 설정 기반 자동 이름
    assert at.text_input(key="sim_scn").placeholder == f"비워 두면 '{name1}'(으)로 저장", at.text_input(key="sim_scn").placeholder
    assert "규칙" in at.selectbox(key="RMFS:pol:pod_selection").label                    # [규칙] 배지
    assert "시뮬레이션(Gurobi) 페이지에서도 기본값" in at.selectbox(key="RMFS:pol:pod_selection").help
    assert not any(b.label.startswith("▶ 정적 계획") for b in at.button)          # 정적 계획은 화면에서 뺌(AI 도우미 도구로만)
    for label in ["▶ 시뮬레이션"]:
        next(b for b in at.button if b.label.startswith(label)).click().run()
        assert not at.exception, f"{label}: {at.exception}"
    sv = at.session_state["scenarios"]["RMFS"]
    assert list(sv) == [name1] and sv[name1]["kind"] == "sim", list(sv)   # 이름이 비면 설정 기반 자동 이름
    assert any(name1 in str(m.value) for m in at.success), "실행 탭 저장 안내 없음"
    go(at, "wh")                                                    # 창고 설정 페이지를 갔다 와도 값·결과가 남음
    md = " ".join(str(m.value) for m in at.markdown)
    assert "nav-done" in md and "시나리오 1개" in md and "아직 실행 안 함" in md and "블록 · Pod" not in md, "사이드바 상태 줄이 없음"
    assert ">최근 시나리오<" in md, "최근 시나리오가 없음"
    at.button(key=f"rs_btn_{sv[name1]['id']}").click().run()       # 최근 시나리오 → 시나리오 비교에서 그 시나리오 선택
    assert at.session_state["page"] == "cmp" and at.session_state["scn_show"] == [name1]
    at.session_state["scn_show"] = []
    go(at, "sim")
    assert at.session_state["last_sim"] == name1
    sid = sv[name1]["id"]
    # ④ 결과: 지표 카드 + 움직임 재생(방금 실행한 시나리오, 기본 열림) + 다음 이름 안내
    assert {"처리량 (주문/h)", "평균 리드타임 (분)", "AMR 가동률 (%)"} <= {m.label for m in at.metric}
    assert at.slider(key=f"run_{sid}_replay") is not None
    assert at.text_input(key="sim_scn").placeholder == f"비워 두면 '{name1} (2)'(으)로 저장"     # 같은 이름이면 (2)
    assert not any(getattr(r, "key", None) == f"scn_{sid}_replay_mode" for r in at.radio), "보기 전인데 결과가 나옴"
    scn_pick(at, name1)                                             # 체크 → 결과 보기
    assert at.session_state["scn_show"] == [name1]
    assert at.button(key="scn_show_btn").label == "결과 보기"
    assert any("가짜 해설 sim" == str(m.value) for m in at.markdown), "AI 해설이 자동으로 안 나옴"
    assert any("AI 생성 · fake" in str(m.value) for m in at.markdown), "AI 해설 상단 배지가 없음"
    assert {f"{k} {i}" for k, i in [("처리량 (주문/시간)", "↑"), ("평균 주문 사이클 타임 (분)", "↓"), ("AMR 평균 가동률 (%)", "○")]} \
        <= {m.label for m in at.metric}, [m.label for m in at.metric]                      # KPI 카드: 좋은 방향 표시
    assert any("도착 대비 처리율" in str(m.delta) for m in at.metric if m.label.startswith("처리량"))
    assert any("시뮬레이터 공통 가정" in e.label for e in at.expander)
    assert any("flow-chip dec" in str(m.value) for m in at.markdown), "공통 가정 흐름 칩이 없음"
    assert not any("결과 요약" in str(m.value) and "res-head" in str(m.value) for m in at.markdown), "규칙 요약 박스가 남아 있음"
    assert not any(str(getattr(r, "key", "")).startswith("scn_") and str(r.key).endswith("_replay_mode") for r in at.radio),         "시나리오 비교 페이지에 움직임 재생이 남아 있음"
    go(at, "sim")
    at.radio(key=f"run_{sid}_replay_mode").set_value("3D").run()   # ④ 결과 카드의 움직임 재생기도 2D/3D
    assert not at.exception, at.exception
    assert not any(getattr(c, "key", None) in ("opt_anim", "opt_anim2") for c in at.checkbox), "움직임 재생 체크박스가 남아 있음"
    go(at, "wh")
    assert any("레이아웃 미리보기" in str(m.value) for m in at.markdown), "창고 설정 미리보기 패널이 없음"
    md = " ".join(str(m.value) for m in at.markdown)
    assert 'class="lg-grid"' in md and "반품구역" in md and "입고구역" in md and "수요 낮음 → 높음" in md, "미리보기 범례가 부족함"
    assert "건물 전체 크기" in md and "kv-tip" in md, "건물 크기 툴팁이 없음"
    at.session_state["wh_subtab"] = "③ 주문 프로필"                    # 하위 탭별 미리보기: 주문 미리보기
    at.run()
    md = " ".join(str(m.value) for m in at.markdown)
    assert "주문 미리보기" in md and "<b>1,000</b>" in md and "<b>250</b>" in md and "상위 20% SKU가 전체 수요의" in md, md[-800:]
    assert any("시뮬레이션 결과가 아닙니다" in str(c.value) for c in at.caption)
    at.session_state["wh_subtab"] = "① 창고 구조"
    at.run()
    assert not any("생성된 창고 레이아웃" in str(t.label) for t in at.tabs), "옛 레이아웃 하위 탭이 남아 있음"
    assert not any(getattr(t, "key", None) == "cmp_robots" for t in at.text_input), "일괄 비교가 남아 있음"
    # 레이아웃 설정 탭: 슬라이더·라디오가 가운데에 있고, 잘못된 값이어도 설정 칸은 남아 고칠 수 있어야 함
    at.number_input(key="RMFS:aisle_width").set_value(2).run()       # 정수 값은 +/- 입력
    # 슬라이더 + 직접 입력칸: 빈 셀 비율은 %로 보이고, 입력칸에서 바꾸면 저장 값(비율)이 바뀜
    assert at.number_input(key="RMFS:empty_ratio#num").value == 15
    at.number_input(key="RMFS:empty_ratio#num").set_value(20).run()
    assert abs(at.session_state["RMFS:empty_ratio"] - 0.2) < 1e-9 and at.slider(key="RMFS:empty_ratio#slider").value == 20
    # 웨이브 간격은 포아송이면 비활성, 평균 라인 수 > 최대 라인 수면 경고
    assert at.number_input(key="RMFS:wave_minutes").disabled
    at.number_input(key="RMFS:mean_lines").set_value(9.0).run()
    assert any("최대 라인 수" in str(w.value) for w in at.warning), "라인 수 검사 경고가 없음"
    at.number_input(key="RMFS:mean_lines").set_value(2.5).run()
    # 예시 불러오기 → 값이 들어감, 기본값으로 되돌리기
    at.selectbox(key="wh_preset").set_value("소형 예시 창고").run()
    assert at.number_input(key="RMFS:n_robots").value == 6 and at.session_state["wh_preset"] is None
    at.button(key="wh_reset").click().run()
    assert at.number_input(key="RMFS:n_robots").value == 15 and abs(at.session_state["RMFS:empty_ratio"] - 0.15) < 1e-9
    # 실행 설정은 두 실행 페이지가 공유: 최적화 페이지에서 바꾸면 휴리스틱 페이지 값도 바뀜
    go(at, "opt")
    if any(getattr(x, "key", None) == "opt:RMFS:sim_minutes" for x in at.number_input):
        at.number_input(key="opt:RMFS:sim_minutes").set_value(45).run()
        go(at, "sim")
        assert at.number_input(key="RMFS:sim_minutes").value == 45
        at.number_input(key="RMFS:sim_minutes").set_value(60).run()
        go(at, "opt")
        assert at.number_input(key="opt:RMFS:sim_minutes").value == 60
    go(at, "wh")
    at.radio(key="RMFS:station_layout").set_value("four").run()
    at.selectbox(key="RMFS:pol:storage_assignment").set_value("class_based").run()   # 창고 설비 탭의 정책 카드
    assert not at.exception, at.exception
    at.number_input(key="RMFS:block_rows").set_value(1).run()
    at.number_input(key="RMFS:block_cols").set_value(1).run()     # pod가 너무 적어 SKU를 못 담음 → 오류 안내
    assert not at.exception and at.error, "잘못된 레이아웃에서 오류 안내가 없음"
    assert at.number_input(key="RMFS:block_cols") is not None
    at.number_input(key="RMFS:block_rows").set_value(3).run()
    at.number_input(key="RMFS:block_cols").set_value(8).run()
    assert not at.exception and not at.error, at.error
    # 시뮬레이션 설정: 정책 전용 값은 그 정책일 때만 입력 가능
    go(at, "sim")
    assert at.number_input(key="RMFS:release_interval").disabled
    at.selectbox(key="RMFS:pol:order_release").set_value("periodic").run()
    assert not at.number_input(key="RMFS:release_interval").disabled
    at.selectbox(key="RMFS:pol:order_release").set_value("immediate").run()
    assert any("에서만 사용" in str(c.value) and "릴리즈" in str(c.value) for c in at.caption), "비활성 안내 문구가 없음"
    at.selectbox(key="RMFS:pol:order_release").set_value("periodic").run()
    # 시뮬레이션 탭은 규칙만: Gurobi 정책이 목록에 없음
    assert all("Gurobi" not in o for o in at.selectbox(key="RMFS:pol:pod_selection").options)
    # 최적화 시뮬레이션 탭: 최적화할 의사결정·솔버 설정 → 실행 → 같은 설정의 규칙 기반과 비교
    from wsim.solver import gurobi_ok
    go(at, "opt")
    if gurobi_ok():
        assert "데모" in at.selectbox(key="RMFS:opt:robot_assignment").label                 # 데모 정책 배지
        assert any("0 = 이벤트 발생 시에만" in str(c.value) for c in at.caption)               # 재최적화 주기 0 안내
        assert any("예상 모델 크기" in str(m.value) and "gauge" in str(m.value) for m in at.markdown)   # 게이지 한 줄
        at.selectbox(key="RMFS:opt:robot_assignment").set_value("__rule__").run()
        assert "규칙" in at.selectbox(key="RMFS:opt:robot_assignment").label
        at.selectbox(key="RMFS:opt:pod_selection").set_value("__rule__").run()     # Gurobi로 고른 게 없으면 솔버 설정 숨김
        assert not any(getattr(x, "key", None) == "RMFS:solver_time_limit" for x in at.number_input), "쓰이지 않는 솔버 설정이 보임"
        at.selectbox(key="RMFS:opt:pod_selection").set_value("gurobi_cover").run()
        assert any(getattr(x, "key", None) == "RMFS:solver_time_limit" for x in at.number_input)
        at.number_input(key="RMFS:reopt_interval").set_value(30.0).run()
        assert at.text_input(key="opt_scn2").placeholder.startswith("비워 두면 '최적화 · AMR 15 · Gurobi 최적 커버")
        b = at.button(key="opt_run")
        assert b.label == "▶ 최적화 시뮬레이션 실행 (의사결정 1개 · 반복 1회)", b.label
        b.click().run()
        assert not at.exception, at.exception
        opt1 = at.session_state["last_opt"]
        assert at.session_state["scenarios"]["RMFS"][opt1]["kind"] == "opt"
        # ④ 결과: 핵심 지표 카드 + 움직임 재생 열기 + '시나리오 비교에서 보기'(체크·보기·탭 이동)
        assert {"처리량 (주문/h)", "평균 리드타임 (분)", "솔버 평균 풀이 시간 (ms)"} <= {m.label for m in at.metric}
        assert at.text_input(key="opt_scn2").placeholder == f"비워 두면 '{opt1} (2)'(으)로 저장"
        oid = at.session_state["scenarios"]["RMFS"][opt1]["id"]
        assert at.slider(key=f"run_{oid}_replay") is not None, "움직임 재생이 안 열림"      # 실행 직후 기본 열림
        at.button(key="opt_replay_btn").click().run()                                    # 닫기
        assert not any(getattr(x, "key", None) == f"run_{oid}_replay" for x in at.slider), "움직임 재생이 안 닫힘"
        at.button(key="opt_goto").click().run()
        assert not at.exception, at.exception
        assert at.session_state["page"] == "cmp" and at.session_state[f"scn_ck_{oid}"]
        assert at.session_state["scn_show"] == [opt1]
        scn_pick(at, opt1)
        osim = at.session_state["opt_sim"]
        assert osim["policies"]["pod_selection"] == "gurobi_cover", osim["policies"]
        assert osim["policies"]["robot_assignment"] == at.session_state["sim"]["policies"]["robot_assignment"]
        assert osim["res"]["solver_stats"], "솔버 실행 기록 없음"
        next(b for b in at.button if b.label == "같은 설정으로 규칙 기반 실행").click().run()
        assert not at.exception, at.exception
        assert at.session_state["sim"]["policies"]["pod_selection"] != "gurobi_cover"
        assert not any(b.label == "같은 설정으로 규칙 기반 실행" for b in at.button), "규칙 기반 비교표가 안 나옴"
        assert any("가짜 해설 opt +비교" == str(m.value) for m in at.markdown), "비교가 생겼는데 해설을 다시 안 씀"
        assert f"{opt1} (규칙 기반)" in at.session_state["scenarios"]["RMFS"] and at.session_state["scn_show"] == [opt1]
        # 반복 2회: 시드별로 규칙·최적화를 각각 돌려 평균 ± 표준편차 비교
        go(at, "opt")
        at.number_input(key="opt_reps").set_value(2).run()
        next(b for b in at.button if b.label.startswith("▶ 최적화 시뮬레이션")).click().run()
        assert not at.exception, at.exception
        m = at.session_state["opt_multi"]
        opt2 = at.session_state["last_opt"]
        scn_pick(at, opt2)
        assert at.session_state["scenarios"]["RMFS"][opt2]["multi"] is m or at.session_state["scenarios"]["RMFS"][opt2]["multi"] == m
        assert len(m["rule"]) == 2 and len(m["opt"]) == 2 and m["seeds"][1] == m["seeds"][0] + 1, m["seeds"]
        assert "처리율 (%)" in m["opt"][0] and "병목" in m["rule"][1]
        assert any("차이 불분명" in str(d.value) or "좋아짐" in str(d.value) or "같음" in str(d.value)
                   for d in at.dataframe), "반복 비교표가 안 나옴"
        go(at, "opt")
        at.number_input(key="opt_reps").set_value(1).run()
    else:   # Gurobi 없음: 빨간 경고 배너 + 실행 버튼 비활성 + 솔버 설정 카드에 '사용 불가'
        assert any("Gurobi를 쓸 수 없습니다" in str(e.value) for e in at.error), "Gurobi 없음 배너가 없음"
        assert at.button(key="opt_run").disabled, "Gurobi가 없는데 실행 버튼이 켜져 있음"
        assert any("Gurobi 사용 불가" in str(m.value) for m in at.markdown)
    # ③ 실행: 시나리오 이름으로 저장 → 시나리오 비교 페이지에 쌓임
    for name, n in [("기준", 15), ("AMR 20대", 20)]:
        go(at, "wh")
        at.number_input(key="RMFS:n_robots").set_value(n).run()
        go(at, "sim")
        at.text_input(key="sim_scn").set_value(name).run()
        next(b for b in at.button if b.label.startswith("▶ 시뮬레이션")).click().run()
        assert not at.exception, at.exception
    sv = at.session_state["scenarios"]["RMFS"]
    assert {"기준", "AMR 20대"} <= set(sv), list(sv)
    assert at.session_state["replay_pick_sim"] == "AMR 20대"                  # ④ 결과: 방금 실행한 시나리오가 골라짐
    assert at.slider(key=f"run_{sv['AMR 20대']['id']}_replay") is not None
    at.button_group(key="replay_pick_sim").set_value("기준").run()           # 다른 시나리오를 고르면 그 움직임 재생기
    assert not at.exception, at.exception
    assert at.slider(key=f"run_{sv['기준']['id']}_replay") is not None
    assert not any(getattr(x, "key", None) == f"run_{sv['AMR 20대']['id']}_replay" for x in at.slider)
    at.button_group(key="replay_pick_sim").set_value(None).run()             # 같은 이름을 다시 눌러 닫기
    assert not at.exception, at.exception
    assert at.session_state["replay_pick_sim"] is None
    sim_ids = {f"run_{v['id']}_replay" for v in sv.values() if v["kind"] == "sim"}
    assert not any(getattr(x, "key", None) in sim_ids for x in at.slider), "닫았는데 움직임 재생기가 남음"
    scn_pick(at, "기준")                                            # 시나리오 비교: 체크 → 보기
    exp = [e for e in at.expander if "이 시나리오의 설정" in e.label]
    assert exp, [e.label for e in at.expander]
    assert at.session_state["scenarios"]["RMFS"]["기준"]["ai"]["summary"] == "가짜 해설 sim", "시나리오 결과가 안 나옴"
    _as.list_models = lambda *a, **k: None                          # Ollama 없음 → 코드 요약으로 대신
    at.session_state["scenarios"]["RMFS"]["기준"].pop("ai")
    at.run()
    assert not at.exception, at.exception
    assert any("코드가 계산한 요약" in str(c.value) for c in at.info)
    assert any("로컬 LLM 서버(Ollama)에 연결할 수 없어" in str(w.value) for w in at.warning), "LLM 없음 경고 배너가 없음"
    _as.list_models = lambda *a, **k: ["qwen3:4b"]
    # 2개 이상 체크 → 비교하기: 기준 선택 · ① 무엇이 다른가 · ② 판정 요약 · ③ KPI 표 · ④ 차트 · ⑤ 솔버 비용 · ⑥ AI 해설
    scn_pick(at, "기준", "AMR 20대")
    assert at.button(key="scn_show_btn").label == "비교하기 (2개)" and at.session_state["cmp_base"] == "기준"
    md = " ".join(str(m.value) for m in at.markdown)
    assert "| AMR 수 (대) | 15 | 20 |" in md, "① 설정 차이에 AMR 수가 안 보임"
    assert '<table class="cmp">' in md and "처리 성과" in md and "자원 사용" in md, "③ KPI 비교표(묶음)가 없음"
    assert "좋아짐" in md and "솔버 비용" in md
    assert "의사결정 평균 계산시간" not in md.split('<table class="cmp">')[1].split("</table>")[0], "솔버 비용이 성과 표에 섞임"
    assert any(str(m.value) == "가짜 비교 해설 기준↔AMR 20대" for m in at.markdown), "비교 AI 해설이 안 나옴"
    assert any("한 번씩 실행한 결과라" in str(m.value) for m in at.info), "1회 실행 안내 배너가 없음"
    eq = [d.value for d in at.dataframe if list(d.value.columns) == ["항목", "값"]]       # 상세 탭의 설정 표
    assert any(((df["항목"] == "AMR 수 (대)") & (df["값"] == "20")).any() for df in eq), "설정 표에 AMR 수가 안 보임"
    at.selectbox(key="cmp_base").set_value("AMR 20대").run()          # 기준 바꾸기
    assert not at.exception and "| AMR 수 (대) | 20 | 15 |" in " ".join(str(m.value) for m in at.markdown)
    # 전체 선택 → 개수 표시, 삭제 → 되돌리기
    at.checkbox(key="scn_all").check().run()
    assert at.button(key="scn_show_btn").label.startswith("비교하기")
    scn_pick(at, "기준", action="삭제")
    assert "기준" not in at.session_state["scenarios"]["RMFS"] and at.session_state["scn_trash"]
    at.button(key="scn_undo").click().run()
    assert "기준" in at.session_state["scenarios"]["RMFS"] and not at.session_state.get("scn_trash")
    scn_pick(at, "기준", action="삭제")
    assert "기준" not in at.session_state["scenarios"]["RMFS"]
    go(at, "sim")
    at.text_input(key="sim_scn").set_value("").run()
    go(at, "wh")
    at.number_input(key="RMFS:n_robots").set_value(15).run()
    go(at, "chat")
    # AI 에이전트(모드 하나): 가짜 LLM으로 실험 분석 제안 적용 / 빠른 응답(설정 변경·취소·적용하고 실행·결과 조회)
    from wsim import assistant, agent
    orig = assistant.list_models
    assistant.list_models = lambda *a, **k: ["qwen3:4b"]
    orig_chat = agent.chat_llm
    try:
        assert not any(getattr(r, "key", None) == "chat_mode" for r in at.radio), "모드 라디오가 남아 있음"
        assert at.button(key="agent_ex_0") and not any(getattr(p, "key", "") == "agent_chip_fast" for p in at.button_group)
        agent.chat_llm = fake_chat(AGENT_SCRIPT2)                       # 실험 분석 → 실험 근거 제안 → 적용
        at.chat_input(key="agent_input").set_value("추천해줘").run()
        assert not at.exception, at.exception
        rec = at.session_state["agent_log"][-1]
        assert rec["answer"] == "AMR 20대를 제안합니다." and rec["proposal"] and not rec["fast_path"], rec
        assert rec["mode"] == agent.MODE_ANALYSIS and any("violet-badge[🧪 실험 분석]" in str(m.value) for m in at.markdown)
        assert any(getattr(p, "key", "") == "agent_chip_fast" for p in at.button_group)   # 대화가 시작되면 예시는 칩으로
        at.button(key=f"ag_apply_{rec['id']}").click().run()
        assert not at.exception, at.exception
        assert at.session_state["RMFS:n_robots"] == 20, at.session_state["RMFS:n_robots"]
        assert at.session_state["agent_log"][-1]["applied_at"] and at.button(key=f"ag_apply_{rec['id']}").disabled
        assert any("✅ 적용됨" in str(m.value) for m in at.markdown)
        at.session_state["RMFS:n_robots"] = 15
        at.run()
        agent.chat_llm = fake_chat([_cs([{"key": "n_robots", "op": "add", "value": 3}])])   # 빠른 응답: 증감 → 취소
        at.chat_input(key="agent_input").set_value("AMR 3대 더 늘려줘").run()
        assert not at.exception, at.exception
        rec = at.session_state["agent_log"][-1]
        assert rec["fast_path"] and rec["mode"] == agent.MODE_FAST and "눌러 주세요" in rec["answer"]
        at.button(key=f"ag_cancel_{rec['id']}").click().run()
        assert at.session_state["RMFS:n_robots"] == 15 and at.session_state["agent_log"][-1]["canceled"]
        assert any("취소했습니다" in str(m.value) for m in at.markdown)
        assert not any("눌러 주세요" in str(m.value) and "AMR" in str(m.value) for m in at.markdown)
        agent.chat_llm = fake_chat([_cs([{"key": "n_robots", "op": "add", "value": 3}])])   # 빠른 응답: 증감 → 적용
        at.chat_input(key="agent_input").set_value("AMR 3대 더 늘려줘").run()
        at.button(key=f"ag_apply_{at.session_state['agent_log'][-1]['id']}").click().run()
        assert at.session_state["RMFS:n_robots"] == 18, at.session_state["RMFS:n_robots"]
        agent.chat_llm = fake_chat([_cs([{"key": "n_stations", "op": "set", "value": 6}], run=True)])
        at.chat_input(key="agent_input").set_value("스테이션 6개로 하고 돌려봐").run()
        b = at.button(key=f"ag_apply_{at.session_state['agent_log'][-1]['id']}")
        assert b.label == "적용하고 실행", b.label
        b.click().run()
        assert not at.exception, at.exception
        assert at.session_state["sim"]["params"]["n_stations"] == 6
        assert "시뮬레이션을 실행했습니다" in at.session_state["agent_log"][-1].get("run_result", "")
        agent.chat_llm = fake_chat([{"thought": "", "tool": "get_last_result", "args": {"query": "처리량"}}])
        at.chat_input(key="agent_input").set_value("처리량 얼마야?").run()
        assert not at.exception, at.exception
        assert "처리량" in at.session_state["agent_log"][-1]["answer"]
    finally:
        assistant.list_models = orig
        agent.chat_llm = orig_chat
    _ag.explain_result, _ag.explain_pair, _as.list_models = orig_explain, orig_pair, orig_lm
    return "5개 페이지(사이드바 메뉴·헤더) + 시나리오 AI 해설 + AI 에이전트(실험 분석 제안 적용 · 빠른 응답 적용·취소·적용하고 실행·결과 조회 · 배지·칩)"


check("Streamlit 콘솔", ui)

print()
if failed:
    print(f"실패 {len(failed)}건: {failed}")
    sys.exit(1)
print("모두 통과")
