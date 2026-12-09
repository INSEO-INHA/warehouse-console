"""로봇 창고 시뮬레이션 콘솔 (Streamlit).

실행:  streamlit run app.py
"""
import html
import json
import os
import re
import time
import uuid
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st

import wsim
from wsim import about, agent, assistant, summary, viz
from wsim.registry import WAREHOUSE_TYPES, default_policies
from wsim.solver import RESTRICTED_LIMIT, gurobi_status

st.set_page_config(page_title="Warehouse Sim", page_icon="🤖", layout="wide")
# 전역 스타일: 디자인 토큰(색·글꼴·둥글기·간격)과 공통 부품 CSS는 styles/console.css 한 곳에서 관리.
# 테마 기본값은 .streamlit/config.toml [theme]에 같은 값으로 둠
_CSS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "styles", "console.css")
with open(_CSS, encoding="utf-8") as _f:
    st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ===================================================================== 앱 셸: 멀티페이지 내비게이션
# 메뉴는 사이드바 하나(st.navigation + 직접 그린 page_link 목록). 페이지 사이 이동 버튼은 콜백에서 go_page(k)로
# '_goto'를 남기고, 다음 실행 맨 위에서 st.switch_page로 옮김(콜백 안에서는 switch_page를 쓸 수 없음).
# 페이지 사이에 넘길 값(체크한 시나리오, [이 조건으로 실행] 설정 등)은 session_state로 넘김.
#
# 지금 페이지에 없는 입력칸의 값은 Streamlit이 실행이 끝날 때 지움 → 페이지를 옮겨도 남도록 매번 다시 넣어 둠
# (파라미터·정책 'RMFS:…', 최적화 실행 설정 'opt:RMFS:…', 실행 탭 이름·반복 수, 시나리오 체크 등. 버튼 키는 넣으면 안 됨)
KEEP_KEYS = ("sim_scn", "opt_scn2", "sim_reps", "opt_reps", "scn_all", "cmp_base", "wh_subtab", "agent_model", "layout_view")
KEEP_PREFIX = ("scn_ck_", "replay_pick_")
for _k in [k for k in st.session_state if isinstance(k, str) and (":" in k or k in KEEP_KEYS or k.startswith(KEEP_PREFIX))]:
    st.session_state[_k] = st.session_state[_k]

# key: (메뉴·헤더 제목, 헤더 한 줄 설명, 메뉴 툴팁, 주소)
PAGE_INFO = {
    "wh": ("창고 설정", "창고 구조·설비·주문 프로필을 정합니다", "창고 구조 · 설비·재고 · 주문 프로필", "warehouse"),
    "sim": ("시뮬레이션(Heuristic)", "처리 시간과 의사결정 규칙을 정하고 실행합니다", "처리 시간 · 의사결정 규칙(휴리스틱) · 실행", "simulation"),
    "opt": ("시뮬레이션(Gurobi)", "선택한 의사결정을 Gurobi로 풀어 실행합니다", "Gurobi로 풀 의사결정 · 솔버 설정 · 실행", "optimization"),
    "cmp": ("시나리오 비교", "저장한 결과를 보고 여러 시나리오를 비교합니다", "결과 보기 · 여러 시나리오 비교", "compare"),
    "chat": ("AI 도우미", "문장으로 설정을 바꾸거나 실험을 요청합니다", "로컬 LLM에게 설정 변경·실험을 문장으로 요청", "assistant"),
}
PAGES = {k: st.Page(lambda: None, title=v[0], url_path=v[3], default=(k == "wh")) for k, v in PAGE_INFO.items()}
_nav = st.navigation(list(PAGES.values()), position="hidden")
if (_goto := st.session_state.pop("_goto", None)) in PAGES:
    st.switch_page(PAGES[_goto])
PAGE = next((k for k, pg in PAGES.items() if pg.url_path == _nav.url_path), "wh")
st.session_state["page"] = PAGE
_nav.run()


def go_page(key):
    """다른 페이지로 이동 (버튼 콜백에서 불러도 됨: 다음 실행 맨 위에서 옮김).
    지금 페이지면 옮기지 않음 — 같은 페이지로 switch_page하면 그 페이지 입력칸 값(체크 등)이 초기화됨."""
    if key != PAGE:
        st.session_state["_goto"] = key


GSTAT = gurobi_status()
# 레이아웃 그림: 확대·축소는 위쪽 도구 막대 버튼으로만. 드래그 확대를 켜는 버튼은 뺌
LAYOUT_CONFIG = {"displayModeBar": True, "displaylogo": False, "doubleClick": False,
                 "modeBarButtonsToRemove": ["zoom2d", "select2d", "lasso2d", "autoScale2d", "sendChartToCloud"]}


# ===================================================================== 사이드바: 창고 타입 · 파라미터 · 정책
# 등록된 창고 타입이 하나(현재 RMFS)면 고르는 칸 없이 바로 씀. 여러 개가 등록되면 선택 칸이 생김
WH_KEYS = [k for k, w in WAREHOUSE_TYPES.items() if w.available]


def icon(name, size=16):
    """콘솔 공통 라인 아이콘 (선 굵기 2, 둥근 끝 — 한 종류로 통일). 사이드바·헤더 배지에 씀."""
    paths = {
        "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/>'
                '<rect x="3" y="14" width="7" height="7" rx="1.5"/><circle cx="17.5" cy="17.5" r="3.5"/>',
        "chat": '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/>',
        "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    }
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>')


with st.sidebar:
    st.markdown(f'<div class="side-brand"><div class="logo">{icon("grid", 17)}</div><div><div class="name">Warehouse Sim</div>'
                f'<div class="sub">{WAREHOUSE_TYPES[WH_KEYS[0]].label.split(" (")[0]} 시뮬레이션 콘솔</div></div></div>',
                unsafe_allow_html=True)
    if len(WH_KEYS) > 1:
        wh_key = st.selectbox("창고 타입", WH_KEYS, key="wh_type", format_func=lambda k: WAREHOUSE_TYPES[k].label)
    else:
        wh_key = WH_KEYS[0]
    wt = WAREHOUSE_TYPES[wh_key]

api = wt.api

def param_widget(p, rich=False, disabled=False):
    """파라미터 입력 위젯 하나. rich=True(가운데 탭)면 p.widget에 따라 라디오·슬라이더로 그림.
    enabled_if가 있으면 그 조건일 때만 입력 가능, slider는 '슬라이더 + 오른쪽 직접 입력칸', scale은 표시 배율(%)."""
    key, hlp = f"{wh_key}:{p.key}", (p.tooltip or None)
    # 값은 session_state에 둔다 → AI 도우미가 '적용'으로 바꿀 수 있음 (value 인자를 함께 주면 경고가 남)
    if key not in st.session_state:
        st.session_state[key] = p.default
    if p.enabled_if and st.session_state.get(f"{wh_key}:{p.enabled_if[0]}") != p.enabled_if[1]:
        disabled = True
    kw = {"disabled": disabled}
    if rich and p.widget == "slider":
        return slider_input(p, key, hlp, disabled)
    if p.options:
        if rich and p.widget == "radio":
            return st.radio(p.label, list(p.options), format_func=p.options.get, help=hlp, key=key, horizontal=True, **kw)
        return st.selectbox(p.label, list(p.options), format_func=p.options.get, help=hlp, key=key, **kw)
    if rich and p.widget == "slider":
        if p.is_float:
            return float(st.slider(p.label, float(p.min), float(p.max), step=float(p.step), help=hlp, key=key, **kw))
        return int(st.slider(p.label, int(p.min), int(p.max), step=int(p.step), help=hlp, key=key, **kw))
    if p.is_float:
        return float(st.number_input(p.label, min_value=float(p.min), max_value=float(p.max),
                                     step=float(p.step), format="%.2f", help=hlp, key=key, **kw))
    return int(st.number_input(p.label, min_value=int(p.min), max_value=int(p.max), step=int(p.step),
                               help=hlp, key=key, **kw))


def slider_input(p, key, hlp, disabled):
    """슬라이더 + 오른쪽 직접 입력칸(값을 크게 보여 줌). 두 위젯은 표시용 키를 쓰고, 저장 값은 key 하나(AI 적용과 공유).
    scale이 있으면 표시만 배율을 곱함(빈 셀 비율 0.15 → 15%)."""
    sc = float(p.scale or 1.0)
    skey, nkey = key + "#slider", key + "#num"
    disp = round(float(st.session_state[key]) * sc, 6)
    for k in (skey, nkey):   # 저장 값이 바뀌었으면(다른 위젯·AI 적용·예시 불러오기) 두 위젯을 맞춤
        if st.session_state.get(k) != disp:
            st.session_state[k] = disp

    def sync(src):
        st.session_state[key] = round(st.session_state[src] / sc, 6) if sc != 1 else st.session_state[src]
    fmt_ = "%.0f" if sc != 1 else "%.1f"
    lo, hi, step = float(p.min) * sc, float(p.max) * sc, float(p.step) * sc
    c1, c2 = st.columns([4, 1.4], vertical_alignment="bottom")
    c1.slider(p.label, lo, hi, step=step, key=skey, help=hlp, format=fmt_, disabled=disabled, on_change=sync, args=(skey,))
    c2.number_input(p.label + " 입력", lo, hi, step=step, key=nkey, format=fmt_, disabled=disabled,
                    label_visibility="hidden", on_change=sync, args=(nkey,))
    return st.session_state[key]


def policy_tip(desc, scope, items):
    """선택 항목 툴팁: 항목 설명 → 적용 범위 → 선택지별 설명 (Param.tooltip과 같은 형식)."""
    return "\n\n".join([desc, scope, "\n".join(f"- **{lbl}**: {d}" for lbl, d in items)])


def policy_widget(dk, dec, label=None):
    """의사결정 정책 드롭다운 + 고른 정책 설명. 규칙(휴리스틱)만 — Gurobi 정책은 시뮬레이션(Gurobi) 페이지에서 고름."""
    names = [n for n, pol in dec.policies.items() if not pol.requires_gurobi]
    pkey = f"{wh_key}:pol:{dk}"
    if st.session_state.get(pkey) not in names:
        st.session_state[pkey] = dec.default if dec.default in names else names[0]
    alt = any(q.requires_gurobi for q in dec.policies.values())
    scope = dec.scope or ("🎯 시뮬레이션(Gurobi) 페이지에서도 기본값으로 사용됨"
                          + (" (그 페이지에서 '규칙 그대로'를 고르면 이 규칙)" if alt else " (이 의사결정은 늘 이 규칙)"))
    tip = policy_tip(dec.description, scope, [(dec.policies[n].label, dec.policies[n].description) for n in names])
    val = st.selectbox(
        f"{dec.label if label is None else label} {BADGE['rule']}", names, key=pkey, disabled=len(names) == 1,
        format_func=lambda n: dec.policies[n].label, help=tip)
    st.caption(first_sentence(dec.policies[val].description) + ("  (선택지 하나)" if len(names) == 1 else ""))
    return val


CENTER_GROUPS = set(wt.main_groups) | set(wt.sim_groups) | {wt.solver_group, wt.run_group}
with st.sidebar:
    params, policies = {}, {}
    nav_box = st.container(key="side_navbox")   # 메뉴: 레이아웃·시나리오 상태(✓, 상태 줄, 개수)를 계산한 뒤 아래에서 채움
    # 가운데 탭에 자리가 없는 파라미터가 있으면 사이드바에 (창고 타입에 따라 생길 수 있음)
    for g in dict.fromkeys(p.group for p in wt.params if not p.used_by and p.group not in CENTER_GROUPS):
        with st.expander(g):
            for p in wt.params:
                if p.group == g and not p.used_by:
                    params[p.key] = param_widget(p)

    recent_box = st.container(key="side_recent")   # 최근 시나리오 (가운데: 화면이 낮으면 이 영역만 스크롤)
    with st.container(key="side_foot"):               # 바닥 고정: 구분선 → 이 콘솔은? → 작성자 두 줄 → 버전
        with st.popover("이 콘솔은?", type="tertiary", key="side_about"):
            _short, _, _long = wt.label.partition(" (")
            st.markdown(f"**{_short}**" + (f" ({_long.rstrip(')')})" if _long else "") + f"\n\n{wt.description}")
            st.markdown("**구성**\n"
                        "- **SimPy** 이산 사건 시뮬레이션: AMR 이동·충돌 회피·피킹을 따라가며 KPI를 집계\n"
                        "- **Gurobi** (선택): 고른 의사결정을 결정 시점마다 MILP로 풂. 없으면 규칙(휴리스틱)만\n"
                        f"- **로컬 LLM** (Ollama, 기본 {assistant.DEFAULT_MODEL}): AI 도우미와 결과 해설 문장. "
                        "계산·판정은 코드가 함")
            _gv = f"Gurobi {GSTAT['version']}" if GSTAT.get("version") else "Gurobi(없음)"
            st.markdown(f'<div class="about-foot">만든 사람: {html.escape(about.author_line())}<br>'
                        f"구성: SimPy 이산사건 시뮬레이션 · {_gv} · 로컬 LLM({html.escape(assistant.DEFAULT_MODEL)})</div>",
                        unsafe_allow_html=True)
        st.markdown(f'<div class="side-author"><div class="aff">{html.escape(about.AUTHOR_AFFILIATION)}</div>'
                    f'<div class="name">{html.escape(about.AUTHOR_NAME)}</div></div>'
                    f'<div class="side-ver">wsim {wsim.__version__}</div>', unsafe_allow_html=True)


# ===================================================================== 공통 함수
@st.cache_data(show_spinner=False)
def cached_layout(wh, params_json, storage_policy):
    return WAREHOUSE_TYPES[wh].api.build_layout(json.loads(params_json), storage_policy)


def get_layout():
    try:
        return cached_layout(wh_key, json.dumps(params, sort_keys=True), policies.get("storage_assignment")), None
    except ValueError as e:
        return None, str(e)


def param_value(p):
    """입력칸이 이 페이지에 없어도 쓸 수 있는 파라미터 값 (param_widget이 돌려줄 값과 같음)."""
    v = st.session_state.get(f"{wh_key}:{p.key}", p.default)
    if p.options or p.widget == "slider":
        return v
    return float(v) if p.is_float else int(v)


def rule_policy(dk, d):
    """의사결정의 규칙(휴리스틱) 정책 값 (policy_widget이 돌려줄 값과 같음)."""
    names = [n for n, q in d.policies.items() if not q.requires_gurobi]
    v = st.session_state.get(f"{wh_key}:pol:{dk}")
    return v if v in names else (d.default if d.default in names else names[0])


# 페이지마다 그 페이지의 입력칸만 그리므로, 시뮬레이션에 넘길 값은 session_state에서 먼저 모두 채워 둠
# (입력칸을 그리면 같은 값으로 다시 채워짐. 솔버 설정은 최적화 페이지에서만 붙임)
for _p in wt.params:
    if _p.group != wt.solver_group and _p.key not in params:
        params[_p.key] = param_value(_p)
for _dk, _d in wt.decisions.items():
    policies[_dk] = rule_policy(_dk, _d)
layout, layout_err = get_layout()


def nav_item(key, mark, status="", tail="", done=False, line=None):
    """사이드바 메뉴 항목: 번호 배지 + 이름 + 아래 상태 줄(지금 상태) + 오른쪽 ✓/개수. 줄 전체가 링크.
    done = 완료(배지 보라), line = 다음 단계로 이어지는 연결선('on' = 완료 구간 보라 / 'off' = 회색 / None = 없음).
    지금 페이지는 연보라 배경 + 왼쪽 막대 + 굵은 글씨 (모양은 CSS: key에 붙인 _active·_done·_lk·_ln)."""
    title, _, tip, _ = PAGE_INFO[key]
    k = (f"nav_{key}" + ("_active" if key == PAGE else "") + ("_done" if done else "")
         + {"on": "_lk", "off": "_ln", None: ""}[line])
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=k):
        st.markdown(mark, unsafe_allow_html=True, width="content")
        with st.container(gap=None, key=f"navtx_{key}"):
            st.page_link(PAGES[key], label=title, help=tip, width="stretch")
            if status:
                st.markdown(f'<div class="nav-status">{html.escape(status)}</div>', unsafe_allow_html=True)
        if tail:
            st.markdown(tail, unsafe_allow_html=True, width="content")


def nav_counts():
    saved = st.session_state.get("scenarios", {}).get(wh_key, {})
    return saved, {k: sum(1 for v in saved.values() if v["kind"] == k) for k in ("sim", "opt")}


with nav_box:
    _saved, _cnt = nav_counts()
    _done = {"wh": layout is not None, "sim": _cnt["sim"] > 0, "opt": _cnt["opt"] > 0,
             "cmp": bool(st.session_state.get("scn_show"))}      # 시나리오 비교: 결과를 한 번이라도 열어 봤으면 완료
    _ok_mark = f'<span class="nav-done" title="완료">{icon("check", 15)}</span>'
    _wh_status = "입력값 확인 필요" if layout is None else ""   # 창고 설정은 상태 줄 없음 (입력 오류일 때만 안내)
    _steps = [("wh", _wh_status), ("sim", f"시나리오 {_cnt['sim']}개" if _cnt["sim"] else "아직 실행 안 함"),
              ("opt", f"시나리오 {_cnt['opt']}개" if _cnt["opt"] else "아직 실행 안 함"),
              ("cmp", f"저장 {len(_saved)}개" if _saved else "저장된 시나리오 없음")]
    st.markdown('<div class="side-label">작업 순서</div>', unsafe_allow_html=True)
    with st.container(gap=None, key="navsteps"):
        for _i, (_k, _st) in enumerate(_steps):
            _nxt = _steps[_i + 1][0] if _i + 1 < len(_steps) else None
            _tail = (f'<span class="nav-count" title="저장된 시나리오 {len(_saved)}개">{len(_saved)}</span>'
                     if _k == "cmp" and _saved else _ok_mark if _done[_k] and _k != "cmp" else "")
            nav_item(_k, f'<span class="nav-n">{_i + 1}</span>', _st, _tail, _done[_k],
                     None if _nxt is None else ("on" if _done[_k] and _done[_nxt] else "off"))
    st.markdown('<div class="side-sep"></div><div class="side-label">도구</div>', unsafe_allow_html=True)
    nav_item("chat", f'<span class="nav-n nav-ic">{icon("chat", 13)}</span>')

PAGE_MARK = {"wh": "1", "sim": "2", "opt": "3", "cmp": "4", "chat": icon("chat", 15)}   # 작업 순서 페이지는 번호, 도구는 아이콘


def page_header(line="", details=None, details_label="ⓘ 자세히", actions=None):
    """모든 페이지 맨 위 헤더: [번호] 제목(24px) + 회색 한 줄(부제 + 이 페이지 설명 + 끝에 'ⓘ 자세히' 링크) / 오른쪽 버튼.
    연한 포인트 색 배경 띠로 본문과 구분. 'ⓘ 자세히'를 누르면 details(마크다운 문자열 또는 그리는 함수)를 헤더 아래에 펼침."""
    title, desc = PAGE_INFO[PAGE][0], PAGE_INFO[PAGE][1]
    okey = f"ph_open_{PAGE}"
    opened = bool(st.session_state.get(okey))
    with st.container(horizontal=True, vertical_alignment="center", gap="medium", key="page_head"):
        with st.container(gap="small", key="ph_left"):
            st.markdown(f'<div class="ph-title"><span class="ph-n">{PAGE_MARK[PAGE]}</span>{html.escape(title)}</div>',
                        unsafe_allow_html=True)
            with st.container(horizontal=True, vertical_alignment="center", gap="small", key="ph_sub"):
                st.markdown(f"{desc}. {line}".strip(), width="content")
                if details:
                    st.button(details_label + (" ▴" if opened else ""), key="ph_more", type="tertiary",
                              on_click=lambda: st.session_state.__setitem__(okey, not opened))
        if actions:
            with st.container(horizontal=True, vertical_alignment="center", width="content", key="ph_actions"):
                actions()
    if details and opened:
        with st.container(border=True, key="ph_details"):
            if callable(details):
                details()
            else:
                st.markdown(details)


def fmt(v, digits=1):
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.{digits}f}"


def _short_policy(label):
    """정책 이름을 짧게: 괄호 설명과 '[예제]' 표시를 뺌 ('최대 커버 (Greedy)' → '최대 커버')."""
    return re.sub(r"\s*\([^)]*\)", "", label.replace("[예제] ", "예제 ")).strip()


def auto_name(kind, p, pol, saved=None):
    """이름을 비웠을 때의 시나리오 이름: 실행 종류 · 주요 설정 · 주요 정책 (창고 타입의 name_parts).
    예) '규칙 · AMR 15 · 최대 커버 · 최근접 로봇'. 이미 있는 이름이면 뒤에 (2), (3)…"""
    saved = st.session_state.get("scenarios", {}).get(wh_key, {}) if saved is None else saved
    parts = ["최적화" if kind == "opt" else "규칙"]
    np_ = getattr(wt, "name_parts", None) or {}
    for k, f in (np_.get("params") or {}).items():
        if k in p:
            parts.append(f.format(f"{p[k]:g}" if isinstance(p[k], float) else p[k]))
    for dk in np_.get("decisions") or []:
        d = wt.decisions.get(dk)
        if d and pol.get(dk) in d.policies:
            parts.append(_short_policy(d.policies[pol[dk]].label))
    base = " · ".join(parts)
    name, i = base, 2
    while name in saved:
        name, i = f"{base} ({i})", i + 1
    return name


def save_scenario(sim, name="", kind="sim", anim=True, prefix="시뮬레이션", view=True, **extra):
    """실행 결과를 시나리오 비교 페이지에 저장. 이름이 비면 설정 기반 자동 이름(auto_name). 같은 이름이면 덮어씀.
    view=True면 실행 탭의 움직임 재생 목록에서 이 시나리오를 바로 골라 둠(그 목록이 그려지기 전에만 호출)."""
    saved = st.session_state.setdefault("scenarios", {}).setdefault(wh_key, {})
    name = (name or "").strip()
    if not name:
        name = auto_name(kind, sim["params"], sim["policies"], saved)
    saved.pop(name, None)                     # 덮어쓸 때도 맨 뒤(최신)로
    saved[name] = {"id": uuid.uuid4().hex[:8], "kind": kind, "params": sim["params"], "policies": sim["policies"],
                   "kpi": {**summary.extras(sim["res"], sim["params"]), **sim["res"]["kpi"]}, "sim": sim, "anim": anim,
                   "time": time.strftime("%H:%M:%S"), **extra}
    sim["name"] = name
    st.session_state[f"last_{kind}"] = name
    if view:
        st.session_state[f"replay_pick_{kind}"] = name   # 실행 탭의 움직임 재생 목록에서도 방금 실행한 것을 고름
    return name


def run_sim(p=None, pol=None, slot="sim", name="", kind="sim", anim=True, prefix="시뮬레이션", save=True, view=True, **extra):
    """시뮬레이션 실행 → session_state[slot]에 두고, save=True면 시나리오로 저장(결과는 시나리오 비교 페이지에서 봄)."""
    p, pol = dict(params if p is None else p), dict(policies if pol is None else pol)
    lay = cached_layout(wh_key, json.dumps(p, sort_keys=True), pol.get("storage_assignment"))
    with st.spinner("시뮬레이션 중..."):
        res = api.run_simulation(p, pol, layout=lay)
    st.session_state[slot] = {"res": res, "params": p, "policies": pol, "wh": wh_key}
    if save:
        save_scenario(st.session_state[slot], name, kind, anim, prefix, view, **extra)
    return res


kpi_lines = summary.kpi_lines   # KPI 질문 답 (AI 에이전트 get_last_result와 같은 함수)


# ===================================================================== 공통 화면 부품
# ▶️ 시뮬레이션(Heuristic) · 🎯 시뮬레이션(Gurobi) · AI 도우미 페이지가 같이 씀: 배지, 한 줄 요약 + ⓘ 자세히, 안내 배너,
# 번호 붙은 단계 카드, 높이를 맞춘 2열 줄, 전체 폭 실행 버튼, 결과 지표 카드, 결과 카드(저장 안내·이동·움직임 재생)
BADGE = {"rule": ":gray-badge[규칙]", "gurobi": ":violet-badge[Gurobi]", "demo": ":orange-badge[데모]",
         "fast": ":blue-badge[⚡ 빠른 응답]", "analysis": ":violet-badge[🧪 실험 분석]"}
REPS_LABEL = "반복 횟수 (시드 수)"
REPS_HELP = ("난수 시드를 시작 시드, +1, …로 바꿔 n번 실행하고 KPI 평균을 냅니다.\n\n"
             "▲ **늘리면**: 평균이 안정되고, 시나리오 비교표에 95% 신뢰구간이 나와 '차이 불확실'을 가려낼 수 있지만 실행 시간이 n배로 늘어납니다.\n\n"
             "▼ **줄이면**: 빨리 끝납니다. 1이면 한 번만 실행해 난수 영향이 결과에 섞입니다.")


def banner(text, tone="note"):
    """안내 배너. note = 연한 노랑(주의해서 볼 점), ok = 초록(완료), info = 파랑(참고)."""
    if tone == "ok":
        st.success(text, icon="✅")
    elif tone == "info":
        st.info(text, icon="💡")
    elif tone == "warn":
        st.warning(text, icon="⚠️")
    elif tone == "error":
        st.error(text, icon="⛔")
    else:
        st.warning(text, icon="ℹ️")


def step_title(n, text):
    """단계 카드 제목: 번호 + 제목."""
    st.markdown(f'<div class="step-h"><span class="step-n">{n}</span>{html.escape(text)}</div>', unsafe_allow_html=True)


@contextmanager
def step_card(n, title, key):
    """번호 붙은 단계 카드 (① 설정 → ② … → ③ 실행 → ④ 결과)."""
    with st.container(border=True, key=key):
        step_title(n, title)
        yield


def eq_row(key):
    """카드를 나란히 두고 높이를 맞추는 줄 (CSS .st-key-eqrow_*, 좁으면 아래로 접힘)."""
    return st.container(horizontal=True, gap="medium", key=f"eqrow_{key}")


def eq_cols(key, n):
    """높이를 맞춘 n열. 열마다 카드를 위에서 아래로 쌓고, 각 열의 마지막 카드가 남는 높이를 채움."""
    with eq_row(key):
        return [st.container(key=f"eqcol_{key}_{i}") for i in range(n)]


def run_button(label, key, disabled=False):
    """실행 버튼: 모든 설정 아래, 전체 폭."""
    return st.button(label, type="primary", key=key, disabled=disabled, width="stretch")


def metric_cards(items):
    """결과 지표 카드 한 줄. items: [{label, value, delta, delta_color, help}, ...]"""
    for col, it in zip(st.columns(len(items)), items):
        col.metric(**it)


def first_sentence(text):
    """설명의 첫 문장만 (입력칸 아래 한 줄 요약용, 전체는 ⓘ 툴팁)."""
    return re.split(r"(?<=[.!?])\s", (text or "").strip(), maxsplit=1)[0]


def param_note(p, v):
    """값의 의미가 모호한 입력(0, 단위 없는 숫자)의 뜻을 입력칸 아래 한 줄로 (Param.note)."""
    t = (p.note(v) if callable(p.note) else p.note) if p.note else None
    if t:
        st.caption(t)


def scenario_name_input(kind, key, p, pol):
    """시나리오 이름 칸. 안내에 비워 두었을 때 실제로 저장될 이름(설정 기반 자동 이름)을 보여 줌."""
    return st.text_input("시나리오 이름", key=key, placeholder=f"비워 두면 '{auto_name(kind, p, pol)}'(으)로 저장",
                         help="실행 결과가 이 이름으로 시나리오 비교 페이지에 저장됩니다. 같은 이름이면 덮어씁니다. "
                              "비워 두면 '실행 종류 · AMR 수 · Pod 선택 · 로봇 배정'으로 이름을 붙이고, "
                              "같은 이름이 있으면 뒤에 (2), (3)…을 붙입니다.").strip()


def run_message(tab):
    """다른 화면(AI 해설의 [이 조건으로 실행])이 넣은 설정 안내를 실행 탭 맨 위에 한 번 보여 줌."""
    msg = st.session_state.pop(f"{tab}_load_msg", None)
    if msg:
        banner(msg, "info")


def run_settings(tab, reps_key, reps_help, target):
    """③ 실행의 실행 단위 설정: 시뮬레이션 시간·워밍업·시작 시드 + 반복 횟수 (시드 수).
    시간·워밍업·시작 시드는 두 실행 탭이 같은 값을 씀(시뮬레이션(Heuristic) 페이지 입력칸이 원본, 시뮬레이션(Gurobi) 페이지는 같은 값을 비추는 입력칸이라
    어느 쪽에서 바꿔도 같이 바뀜). 반복 횟수는 탭마다 따로."""
    rps = [p for p in wt.params if p.group == wt.run_group]
    cols = st.columns(len(rps) + 1)
    for c, p in zip(cols, rps):
        with c:
            if tab == "sim":
                target[p.key] = v = param_widget(p, rich=True)
            else:
                raw, mkey = f"{wh_key}:{p.key}", f"{tab}:{wh_key}:{p.key}"
                if raw not in st.session_state:
                    st.session_state[raw] = p.default
                if st.session_state.get(mkey) != st.session_state[raw]:
                    st.session_state[mkey] = st.session_state[raw]
                cast = float if p.is_float else int
                v = st.number_input(p.label, cast(p.min), cast(p.max), step=cast(p.step), key=mkey,
                                    help=p.tooltip + "\n\n(시뮬레이션(Heuristic) 페이지와 같은 값)",
                                    on_change=lambda r=raw, m=mkey: st.session_state.__setitem__(r, st.session_state[m]))
                target[p.key] = v
            param_note(p, v)
    if reps_key not in st.session_state:   # 기본값은 session_state로 (페이지 이동 때 값을 다시 넣어 두므로 value 인자와 겹치지 않게)
        st.session_state[reps_key] = 1
    return int(cols[-1].number_input(REPS_LABEL, 1, 5, key=reps_key, help=reps_help))


def seed_kpis(rec):
    """시드를 바꿔 반복 실행한 시나리오면 시드별 KPI 목록(최적화는 최적화 쪽), 1회 실행이면 None."""
    if rec.get("reps"):
        return rec["reps"]["runs"]
    if rec.get("multi"):
        return rec["multi"]["opt"]
    return None


def mean_kpis(rows, keys):
    out = {}
    for k in keys:
        xs = [x[k] for x in rows if _ok(x.get(k))]
        out[k] = float(np.mean(xs)) if xs else None
    return out


def run_summary(p):
    """실행 버튼에 붙일 설정 요약 (창고 타입의 run_summary: 파라미터 key → 형식)."""
    return " · ".join(f.format(f"{p[k]:g}" if isinstance(p[k], float) else p[k])
                      for k, f in wt.run_summary.items() if k in p)


def goto_scenario(name):
    """'시나리오 비교에서 보기'·사이드바 최근 시나리오: 그 시나리오만 체크하고 보기 상태로 둔 뒤 시나리오 비교 페이지로 이동."""
    saved = st.session_state.get("scenarios", {}).get(wh_key, {})
    rec = saved.get(name)
    if not rec:
        return
    for v in saved.values():
        st.session_state[f"scn_ck_{v['id']}"] = v is rec
    st.session_state["scn_show"] = [name]
    st.session_state["scn_msg"] = None
    go_page("cmp")


KIND_LABEL = {"sim": ":blue-badge[휴리스틱]", "opt": ":violet-badge[최적화]"}   # 시나리오 유형 배지 (모든 화면 공통)


def recent_scenarios(n=3):
    """사이드바 가운데 '최근 시나리오': 최근 저장된 n개 (이름 + 유형 배지 + 처리량). 누르면 시나리오 비교에서 그 시나리오를 엶."""
    saved = st.session_state.get("scenarios", {}).get(wh_key, {})
    if not saved:
        return
    with recent_box:
        st.markdown('<div class="side-sep"></div><div class="side-label">최근 시나리오</div>', unsafe_allow_html=True)
        for name in list(saved)[::-1][:n]:
            rec = saved[name]
            thr = rec["kpi"].get("처리량 (주문/시간)")
            with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"rsrow_{rec['id']}"):
                st.button(name, key=f"rs_btn_{rec['id']}", type="tertiary", width="stretch", on_click=goto_scenario,
                          args=(name,), help=f"{name} · {rec['time']} 저장 · 누르면 시나리오 비교에서 엽니다")
                st.markdown(KIND_LABEL.get(rec["kind"], ""), width="content")
                st.markdown(f'<span class="rs-kpi">{fmt(thr, 0)}/h</span>' if _ok(thr) else "", unsafe_allow_html=True,
                            width="content")


CORE_CARDS = [("처리량 (주문/시간)", "처리량 (주문/h)", "normal", 1),
              ("평균 주문 사이클 타임 (분)", "평균 리드타임 (분)", "inverse", 2),
              ("AMR 1대당 주행거리 (m/시간)", "AMR 이동거리 (m/h·대)", "inverse", 0)]


def _ok(v):
    return isinstance(v, (int, float, np.number)) and not (isinstance(v, float) and np.isnan(v))


def core_cards(kpi, ref=None, what="", tip=""):
    """처리량·평균 리드타임·AMR 이동거리 카드. ref가 있으면 그 대비 차이(%)."""
    out = []
    for k, label, dcol, d in CORE_CARDS:
        v, r = kpi.get(k), (ref or {}).get(k)
        pct = (v - r) / abs(r) * 100 if _ok(v) and _ok(r) and r else None
        out.append(dict(label=label, value=fmt(v, d), help=k + tip, **delta_args(pct, "%", what, dcol)))
    return out


def delta_args(change, unit, what, color):
    """지표 카드의 차이 표시. 차이가 없으면(0.05 미만) 색·화살표 없이 '변화 없음'."""
    if change is None:
        return {}
    if abs(change) < 0.05:
        return dict(delta=f"변화 없음 (vs {what})", delta_color="off", delta_arrow="off")
    return dict(delta=f"{change:+.1f}{unit} vs {what}", delta_color=color)


def result_card(kind, n, cards):
    """실행 탭 공용 결과 카드: 저장 안내 + [시나리오 비교에서 보기 →] [🎬 AMR 움직임 재생] + 지표 카드 + 움직임 재생.
    cards(name, rec, saved) → (지표 카드 목록, 아래 한 줄 설명). 움직임 재생은 방금 실행한 시나리오가 골라진 채 열림."""
    saved = st.session_state.get("scenarios", {}).get(wh_key, {})
    name = st.session_state.get(f"last_{kind}")
    rec = saved.get(name)
    if not rec:
        return
    okey = f"{kind}_replay_open"
    open_ = st.session_state.get(okey, True)
    with step_card(n, "결과", key=f"{kind}_result"):
        banner(f"**'{name}'** 결과를 저장했습니다 ({rec['time']}). 시나리오 비교 페이지에 쌓였습니다.", "ok")
        with st.container(horizontal=True):
            st.button("시나리오 비교에서 보기 →", key=f"{kind}_goto", type="primary", on_click=goto_scenario, args=(name,))
            st.button("🎬 AMR 움직임 재생 닫기" if open_ else "🎬 AMR 움직임 재생", key=f"{kind}_replay_btn",
                      on_click=lambda: st.session_state.__setitem__(okey, not open_))
        items, note = cards(name, rec, saved)
        metric_cards(items)
        if note:
            st.caption(note)
        if open_:
            run_replay(kind)


recent_scenarios()


def sim_cards(name, rec, saved):
    """▶️ 시뮬레이션 결과 지표: 처리량·리드타임·이동거리·AMR 가동률 (직전 시뮬레이션 시나리오 대비)."""
    keys = [c[0] for c in CORE_CARDS] + ["AMR 평균 가동률 (%)"]
    k = mean_kpis(seed_kpis(rec), keys) if seed_kpis(rec) else rec["kpi"]
    sims = [n for n, v in saved.items() if v["kind"] == "sim"]
    prev = sims[sims.index(name) - 1] if sims.index(name) > 0 else None
    ref = (mean_kpis(seed_kpis(saved[prev]), keys) if seed_kpis(saved[prev]) else saved[prev]["kpi"]) if prev else None
    items = core_cards(k, ref, "직전")
    u, ru = k.get("AMR 평균 가동률 (%)"), (ref or {}).get("AMR 평균 가동률 (%)")
    items.append(dict(label="AMR 가동률 (%)", value=fmt(u, 1), help="AMR 평균 가동률. 높다고 좋은 것은 아닙니다(85% 이상이면 병목 신호).",
                      **delta_args(u - ru if _ok(u) and _ok(ru) else None, "%p", "직전", "off")))
    note = f"병목 판정: {rec['kpi'].get(summary.BOTTLENECK, '—')} · "
    if rec.get("reps"):
        note += f"시드 {len(rec['reps']['runs'])}개 평균 · "
    note += f"차이는 직전 시뮬레이션 시나리오 '{prev}' 대비" if prev else "처음 실행한 시나리오라 비교할 직전 결과가 없습니다"
    return items, note + " · 전체 KPI·그래프는 시나리오 비교에서 볼 수 있습니다"






# ===================================================================== 1-a. 창고 설정 (사이드바 대신 가운데에서 입력)
WH_CHECKS = []   # 이번 화면의 입력 검사 결과 [(관련 key 목록, 안내 문장)] (창고 타입의 input_checks)


def field_count(items):
    return sum(2 if getattr(x, "widget", "") else 1 for x in items)


def param_field(p, target=None):
    """입력칸 하나 + 아래 한 줄(조건부 비활성 안내 / 값의 뜻 / 입력 검사 경고)."""
    target = params if target is None else target
    target[p.key] = v = param_widget(p, rich=True)
    if p.enabled_if and st.session_state.get(f"{wh_key}:{p.enabled_if[0]}") != p.enabled_if[1]:
        src = next(q for q in wt.params if q.key == p.enabled_if[0])
        st.caption(f"{(src.options or {}).get(p.enabled_if[1], p.enabled_if[1]).split(' (')[0]} 방식에서만 사용")
    else:
        param_note(p, v)
    for keys, msg in WH_CHECKS:
        if p.key == keys[-1]:
            st.caption(f":red[⚠ {msg}]")
    return v


def field_card(sec, items, key):
    """설정 카드 하나: 소제목 + 입력칸(두 칸씩 나란히, 라디오·슬라이더는 한 줄 전체) + 정책 드롭다운([규칙])."""
    with st.container(border=True, key=key):
        st.markdown(f'<div class="stage-h">{html.escape(sec)}</div>', unsafe_allow_html=True)
        buf = []

        def flush():
            if len(buf) == 1:                 # 칸 하나면 카드 전체 폭 (좁은 칸에 라벨이 꺾이지 않게)
                param_field(buf[0])
            for i in range(0, len(buf) if len(buf) > 1 else 0, 2):
                for c, q in zip(st.columns(2), buf[i:i + 2]):
                    with c:
                        param_field(q)
            buf.clear()
        for x in items:
            if isinstance(x, tuple):          # (의사결정 key, Decision)
                flush()
                policies[x[0]] = policy_widget(x[0], x[1])
            elif x.widget:
                flush()
                param_field(x)
            else:
                buf.append(x)
        flush()


def group_cards(gi, g):
    """창고 설정 하위 탭 하나: 소제목(section)마다 카드. 칸이 하나뿐인 카드는 옆 카드와 한 줄에 두고
    폭을 입력칸 수에 맞춰 나눔(빈 공간이 생기지 않게). 그 외 카드는 왼쪽 패널 전체 폭."""
    gps = [p for p in wt.params if p.group == g and not p.used_by]
    secs = list(dict.fromkeys([p.section or g for p in gps]
                              + [d.section or d.label for d in wt.decisions.values() if d.group == g]))
    items = {sec: [p for p in gps if (p.section or g) == sec]
             + [(dk, d) for dk, d in wt.decisions.items() if d.group == g and (d.section or d.label) == sec] for sec in secs}
    i = 0
    while i < len(secs):
        a = secs[i]
        b = secs[i + 1] if i + 1 < len(secs) else None
        if b and min(field_count(items[a]), field_count(items[b])) <= 1:
            with eq_row(f"wh{gi}_{i}"):
                for k, sec in enumerate((a, b)):
                    field_card(sec, items[sec], key=f"w{min(4, field_count(items[sec]))}_whc{gi}_{i + k}")
            i += 2
        else:
            field_card(a, items[a], key=f"whc{gi}_{i}")
            i += 1


def apply_preset(name_key):
    """예시 불러오기: 창고 타입의 프리셋 값을 넣고 선택은 바로 풂."""
    name = st.session_state.get(name_key)
    for k, v in (wt.presets.get(name) or {}).items():
        st.session_state[f"{wh_key}:{k}"] = v
    st.session_state[name_key] = None
    if name:
        st.session_state["wh_msg"] = f"'{name}' 값을 불러왔습니다."


def reset_wh_defaults():
    """창고 설정(①②③)과 그 안의 정책을 코드 기본값으로."""
    for p in wt.params:
        if p.group in wt.main_groups:
            st.session_state[f"{wh_key}:{p.key}"] = p.default
    for dk, d in wt.decisions.items():
        if d.group in wt.main_groups:
            st.session_state[f"{wh_key}:pol:{dk}"] = d.default
    st.session_state["wh_msg"] = "창고 설정을 기본값으로 되돌렸습니다."


CIRCLED = "①②③④⑤⑥⑦⑧⑨"
if PAGE == "wh":
    _cur = {p.key: st.session_state.get(f"{wh_key}:{p.key}", p.default) for p in wt.params}
    WH_CHECKS[:] = wt.input_checks(_cur) if wt.input_checks else []
    if WH_CHECKS:   # 검사에 걸린 입력칸은 빨간 테두리
        # Streamlit은 key의 영문·숫자·_·- 외 글자를 클래스 이름에서 '-'로 바꿈 ('RMFS:mean_lines' → st-key-RMFS-mean_lines)
        st.markdown("<style>" + "".join(f'.st-key-{re.sub(r"[^0-9A-Za-z_-]", "-", f"{wh_key}:{k}")} [data-testid="stNumberInputContainer"] '
                                        "{ border: 2px solid #ef4444 !important; }" for keys, _ in WH_CHECKS for k in keys)
                    + "</style>", unsafe_allow_html=True)
    def wh_actions():
        if wt.presets:
            st.selectbox("예시 불러오기", list(wt.presets), index=None, placeholder="예시 불러오기", key="wh_preset",
                         label_visibility="collapsed", width=180, on_change=apply_preset, args=("wh_preset",),
                         help="소형·중형·대형 예시 창고 값을 한 번에 넣습니다. 중형이 코드 기본값입니다.")
        st.button("기본값으로 되돌리기", key="wh_reset", on_click=reset_wh_defaults)
    page_header("값을 바꾸면 오른쪽 미리보기가 바로 바뀝니다.", actions=wh_actions)
    if st.session_state.get("wh_msg"):
        st.toast(st.session_state.pop("wh_msg"), icon="✅")
    wh_left, wh_right = st.columns([3, 2], gap="medium")
    with wh_left:
        mains = [g for g in wt.main_groups if any(p.group == g for p in wt.params)]
        if not mains:
            st.info("이 창고 타입은 따로 정할 창고 설정 항목이 없습니다.")
        # key를 줘서 고른 하위 탭을 기억함(입력 경고 배너가 생겨 화면 구조가 바뀌어도 ①로 돌아가지 않게)
        sub_tabs = st.tabs([f"{CIRCLED[i]} {g}" for i, g in enumerate(mains)], key="wh_subtab", on_change="rerun") if mains else []
        for gi, (g, gt) in enumerate(zip(mains, sub_tabs)):
            with gt:
                group_cards(gi, g)
    preview_box = wh_right.container(border=True, key="wh_preview")


# ===================================================================== 2-a. 시뮬레이션 탭 (① 처리 시간 → ② 의사결정 규칙 → ③ 실행 → ④ 결과)
def decision_card(title, items, key):
    """결정 지점 카드: 정책 드롭다운 + 그 정책에서만 쓰는 값(고른 정책일 때만 입력 가능)."""
    m = re.match(r"^([\u2460-\u2473])\s*(.*)$", title)
    num, text = (str(ord(m.group(1)) - 0x2460 + 1), m.group(2)) if m else ("", title)
    with st.container(border=True, key=key):
        st.markdown(f'<div class="stage-h">{f"<span class=stage-n>결정 지점 {num}</span>" if num else ""}'
                    f'{html.escape(text)}</div>', unsafe_allow_html=True)
        for k, (dk, d) in enumerate(items):
            if k:
                st.markdown("---")
            policies[dk] = policy_widget(dk, d)
            for p in wt.params:
                if p.used_by and p.used_by[0] == dk:
                    on = policies[dk] == p.used_by[1]
                    params[p.key] = param_widget(p, rich=True, disabled=not on)
                    if on:
                        param_note(p, params[p.key])
                    else:
                        st.caption(f"'{_short_policy(d.policies[p.used_by[1]].label)}' {d.label}에서만 사용")


SIM_DETAILS = ("- 주문은 창고 설정 페이지의 **③ 주문 프로필**(도착 방식·주문량·라인 수·수요 편중)대로 자동으로 만들어집니다. "
               "시뮬레이션 시간·워밍업·시작 시드는 아래 ③ 실행에서 정합니다(시뮬레이션(Gurobi) 페이지와 같은 값).\n"
               "- SimPy 이산 사건 시뮬레이션으로 AMR 이동·충돌 회피·피킹을 따라가고, KPI는 워밍업 이후 구간으로 집계합니다.\n"
               "- 이 페이지는 규칙(휴리스틱)만 씁니다. Gurobi로 푸는 실험은 시뮬레이션(Gurobi) 페이지에서 합니다.\n"
               "- 결과는 시나리오 비교 페이지에 시나리오로 저장되고, 거기서 다른 시나리오와 비교합니다.")

if PAGE == "sim":
    page_header("규칙(휴리스틱)만 쓰고, 창고·주문 조건은 창고 설정 페이지 값을 씁니다.", SIM_DETAILS)
    run_message("sim")
    ops = [p for p in wt.params if p.group in wt.sim_groups and not p.used_by]
    with step_card(1, " · ".join(wt.sim_groups), "sim_step1"):
        secs = list(dict.fromkeys(p.section or p.group for p in ops))
        for col, sec in zip(st.columns(len(secs)) if secs else [], secs):
            with col:
                st.markdown(f"**{sec}**")
                ps = [p for p in ops if (p.section or p.group) == sec]
                for r in range(0, len(ps), 2):
                    for c, p in zip(st.columns(2), ps[r:r + 2]):
                        with c:
                            params[p.key] = param_widget(p, rich=True)
                            param_note(p, params[p.key])
    with step_card(2, "의사결정 규칙", "sim_step2"):
        st.caption("결정 지점마다 규칙을 하나씩 고릅니다. 시뮬레이션(Gurobi) 페이지에서 Gurobi로 고르지 않은 의사결정에도 여기 규칙이 쓰입니다.")
        decs = [(dk, d) for dk, d in wt.decisions.items() if d.group not in wt.main_groups]
        stages = list(dict.fromkeys(d.stage or "기타" for _, d in decs))
        # 결정 지점을 순서대로 두 열에 나눠 쌓음(왼쪽 앞 지점들, 오른쪽 뒤 지점들). 열 분량(드롭다운 + 정책 전용 값 수)을
        # 비슷하게 나누고, 각 열의 마지막 카드가 남는 높이를 채워 빈 공간이 생기지 않게 함
        weight = [sum(1 + sum(1 for p in wt.params if p.used_by and p.used_by[0] == dk)
                      for dk, d in decs if (d.stage or "기타") == sg) for sg in stages]
        cut_at = min(range(1, len(stages)), key=lambda k: abs(sum(weight[:k]) - sum(weight[k:]))) if len(stages) > 1 else 1
        for ci, col in enumerate(eq_cols("sim_dec", 2)):
            with col:
                for sj, sg in enumerate(stages[:cut_at] if ci == 0 else stages[cut_at:], start=0 if ci == 0 else cut_at):
                    decision_card(sg, [(dk, d) for dk, d in decs if (d.stage or "기타") == sg], key=f"sim_stage{sj}")
        # 결정 지점 카드에 붙지 않은 '정책 전용 값'(정책이 없는 경우)도 빠짐없이
        for p in wt.params:
            if p.used_by and p.key not in params:
                params[p.key] = p.default
    with step_card(3, "실행", "sim_step3"):
        scn_name = scenario_name_input("sim", "sim_scn", params, policies)
        sim_reps = run_settings("sim", "sim_reps", REPS_HELP, params)
        sim_clicked = run_button(f"▶ 시뮬레이션 실행 ({run_summary(params)} · 반복 {sim_reps}회)", "sim_run")
        sim_box = st.container()        # 진행 표시 (실행은 레이아웃을 만든 뒤 아래에서)
    sim_result_box = st.container()     # ④ 결과

layout, layout_err = get_layout()

@st.dialog("🗺️ 생성된 창고 레이아웃", width="large")
def layout_dialog():
    """미리보기의 [크게 보기]: 큰 2D 그림(또는 3D) + 표시 구역 설명 + 상위 SKU 표."""
    lmode = "2D"
    if hasattr(api, "layout_html_3d"):
        lmode = st.radio("보기", ["2D", "3D"], horizontal=True, key="layout_view",
                         help="3D는 Three.js로 그린 입체 보기입니다(인터넷 연결 필요). 마우스로 회전·확대할 수 있습니다.")
    if lmode == "3D":
        st.iframe(api.layout_html_3d(layout), height=api.LAYOUT3D_HEIGHT)
    else:
        st.plotly_chart(viz.layout_figure(layout), width="stretch", config=LAYOUT_CONFIG, key="layout_big")
    st.caption("시뮬레이션에는 보관구역과 워크스테이션만 쓰이고, 입고·반품·출고 구역과 도크는 위치를 보여 주는 표시용입니다. "
               "pod 색은 담긴 SKU들의 수요 합으로, ② 설비·재고의 SKU 보관 배치 정책에 따라 달라집니다.")
    with st.expander("상위 10개 SKU 수요·복제 수"):
        top = np.argsort(-layout.demand)[:10]
        st.dataframe(pd.DataFrame({"SKU": top, "수요 비중(%)": (layout.demand[top] * 100).round(1),
                                   "보관 pod 수": layout.copies[top]}), hide_index=True, width="stretch")


def kv_list(d, tips=None):
    """짧은 항목·값 목록 (미리보기 패널 요약). tips: 항목 → ⓘ 툴팁."""
    tips = tips or {}

    def key_html(k):
        t = tips.get(k)
        return html.escape(str(k)) + (f' <i class="kv-tip" title="{html.escape(t)}">ⓘ</i>' if t else "")
    return '<div class="kv">' + "".join(f"<div><span>{key_html(k)}</span><b>{html.escape(str(v))}</b></div>"
                                        for k, v in d.items()) + "</div>"


PREVIEW_W = 406   # 미리보기 지도 폭(px) 가정: 이 폭에서 좌우 여백 없이 꽉 차도록 높이를 정함


def wh_subgroup():
    """창고 설정에서 지금 고른 하위 탭의 그룹 이름 (탭 이름 '① 창고 구조' → '창고 구조')."""
    cur = st.session_state.get("wh_subtab") or ""
    mains = [g for g in wt.main_groups if any(p.group == g for p in wt.params)]
    return next((g for g in mains if cur.endswith(g)), mains[0] if mains else None)


def group_preview(pv):
    """하위 탭별 미리보기 카드 (창고 타입의 previews): 항목·값 + 순위 곡선 + 안내. 지금 설정값만으로 하는 단순 계산."""
    st.markdown(f'<div class="pv-title">{html.escape(pv["title"])}</div>', unsafe_allow_html=True)
    st.markdown(kv_list({k: v for k, v, _ in pv["items"]}, {k: t for k, _, t in pv["items"] if t}), unsafe_allow_html=True)
    if pv.get("curve") is not None:
        st.caption(pv.get("curve_caption", ""))
        st.plotly_chart(viz.rank_curve_figure(pv["curve"]), width="stretch", key="wh_curve",
                        config={"displayModeBar": False, "doubleClick": False})
    for n in pv.get("notes") or []:
        st.markdown(f":violet[{n}]")
    st.caption("지금 설정값만으로 한 단순 계산이며, 시뮬레이션 결과가 아닙니다.")


if PAGE == "wh":
    with preview_box:
        st.markdown('<div class="stage-h">🗺️ 레이아웃 미리보기</div>', unsafe_allow_html=True)
        for _, msg in WH_CHECKS:
            banner(msg, "warn")
        if layout_err:
            banner("입력값을 확인해 주세요:\n\n" + layout_err, "error")
        else:
            ew, eh = viz.layout_extent(layout)
            st.plotly_chart(viz.layout_figure(layout, compact=True, height=int(min(520, max(200, PREVIEW_W * eh / ew)))),
                            width="stretch", key="wh_mini", config={"displayModeBar": False, "doubleClick": False})
            st.markdown(viz.layout_legend_html(layout), unsafe_allow_html=True)
            pv_fn = (wt.previews or {}).get(wh_subgroup())
            if pv_fn:
                group_preview(pv_fn(params, layout))
            else:
                st.markdown(kv_list(layout.summary(), layout.summary_help() if hasattr(layout, "summary_help") else None),
                            unsafe_allow_html=True)
            if st.button("🔍 크게 보기", key="wh_big", width="stretch"):
                layout_dialog()

# ===================================================================== 5. AI 도우미 (로컬 LLM 에이전트, 입력 오류가 있어도 쓸 수 있게 먼저 그림)
# 화면은 에이전트 하나. 처리 방식은 에이전트(LLM)가 도구를 고르며 정하고, 화면은 실제로 쓴 도구를 보고
# '⚡ 빠른 응답'(시뮬레이션을 새로 돌리지 않음) / '🧪 실험 분석'(시뮬레이션 여러 번) 배지만 붙인다(agent.response_mode).
FAST, ANALYSIS = agent.MODE_FAST, agent.MODE_ANALYSIS
MODE_BADGE = {FAST: BADGE["fast"], ANALYSIS: BADGE["analysis"]}
AGENT_EXAMPLES = [(FAST, "AMR 3대 더 늘려줘"), (FAST, "처리량 얼마야?"),
                  (ANALYSIS, "AMR 몇 대가 적정이야?"), (ANALYSIS, "Pod 선택을 Gurobi로 풀면 나아져?")]
AGENT_COLS = ["처리량(주문/h)", "평균 사이클(분)", "P95 사이클(분)", "AMR 가동률(%)", "스테이션 가동률(%)",
              "종료 시 대기 주문", "병목", "설정"]
TOOL_NOW = {"run_experiments": "실험 시뮬레이션 준비 중…", "run_optimization": "Gurobi 최적화 시뮬레이션 실행 중…",
            "run_static_plan": "정적 계획(MILP) 푸는 중…", "get_run_details": "세부 결과 확인 중…",
            "propose_settings": "설정 변경 제안 만드는 중…"}
# 적용·취소가 끝난 답변에서 지울 안내 문장 ("아래에서 적용을 눌러 주세요." 등)
ASK_SENT = re.compile(r"[^.!?\n]*(?:눌러 ?주세요|적용하면 바로 시뮬레이션을 실행합니다)[.!?]?[ \t]*")


def _agent_rec(rid):
    return next((r for r in st.session_state.get("agent_log", []) if r.get("id") == rid), None)


def agent_apply(wh, rid):
    """제안 적용: 표에서 '적용'이 켜진 항목만 콘솔 설정에 넣음. 제안에 실행 플래그가 있으면 다음 화면에서 바로 시뮬레이션."""
    rec = _agent_rec(rid)
    if not rec or rec.get("applied") or rec.get("canceled") or not (rec.get("proposal") or rec.get("run")):
        return
    edits = (st.session_state.get(f"ag_tbl_{rid}") or {}).get("edited_rows", {})
    done = []
    for i, c in enumerate(rec.get("proposal") or []):
        if not edits.get(i, edits.get(str(i), {})).get("적용", True):
            continue
        st.session_state[f"{wh}:pol:{c['key']}" if c["kind"] == "policy" else f"{wh}:{c['key']}"] = c["new"]
        done.append(f"{c['label']} → {c['new_d']}")
    rec["applied"] = done or (["설정은 그대로"] if rec.get("run") else ["고른 항목이 없어 바꾸지 않았습니다."])
    rec["applied_at"] = time.strftime("%H:%M:%S")
    if rec.get("run"):
        st.session_state["agent_run"] = rid


def agent_cancel(rid):
    rec = _agent_rec(rid)
    if rec and not rec.get("applied"):
        rec["canceled"] = time.strftime("%H:%M:%S")


def agent_answer(rec):
    """답변 본문. 제안을 적용·취소한 뒤에는 '눌러 주세요' 안내를 지우고 결과 한 문장으로 바꿈."""
    a = rec["answer"]
    if not (rec.get("applied") or rec.get("canceled")):
        return a
    head, sep, rest = a.partition("\n\n")
    head = ASK_SENT.sub("", head).replace("지금 설정 그대로 시뮬레이션을 실행할까요?", "지금 설정 그대로 실행하는 요청입니다.").rstrip()
    if rec.get("canceled"):
        tail = "취소했습니다. 설정은 바뀌지 않았습니다."
    elif rec.get("proposal"):
        tail = "적용했습니다." + (" 이어서 시뮬레이션을 실행했습니다." if rec.get("run") else "")
    else:
        tail = "시뮬레이션을 실행했습니다."
    return f"{head} {tail}".strip() + sep + rest


def mode_time(mode):
    """예상 시간: 이 PC에서 실제로 걸린 시간(최근 5회 평균). 아직 없으면 고정 숫자 대신 대략적인 안내."""
    ts = [r["total_time"] for r in st.session_state.get("agent_log", []) if r.get("mode") == mode and "total_time" in r]
    if ts:
        return f"이 PC 최근 평균 **{np.mean(ts[-5:]):.0f}초** ({len(ts)}회 측정)"
    return ("모델·PC에 따라 수십 초" if mode == FAST else "모델·PC에 따라 수십 초~몇 분") + " (첫 질문은 모델을 올리느라 더 걸림)"


def agent_event(ev, box, kp):
    """에이전트 단계 하나를 화면(box)에 그림. kp: 위젯 키 접두어(같은 표가 여러 번 나와도 겹치지 않게)."""
    if ev["type"] == "llm":
        nxt = "최종 답변 작성" if ev["tool"] == "answer" else f"`{ev['tool']}` 호출"
        box.markdown(f"**{ev['step']}단계 · 생각** :gray[({ev['secs']:.1f}초)]  \n{ev.get('thought') or '…'} → {nxt}")
    elif ev["type"] == "tool":
        res = ev.get("result") or {}
        box.markdown(f"{agent.tool_title(ev)} :gray[({ev['secs']:.1f}초)]")
        if res.get("results"):
            df = pd.DataFrame(res["results"]).set_index("실험")
            box.dataframe(df[[c for c in AGENT_COLS if c in df.columns]], width="stretch", key=f"{kp}_df")
        for e in res.get("errors", []):
            box.caption("⚠️ " + e)
        if res.get("error"):
            box.warning(res["error"])
        elif ev["name"] == "get_run_details":
            box.json(res, expanded=False)
        elif ev["name"] == "propose_settings":
            box.caption("📝 설정 변경 제안을 아래 카드에 표시했습니다.")
    elif ev["type"] == "repeat":
        box.caption("↺ 같은 도구를 같은 값으로 다시 부르려 해서, 반복을 멈추고 바로 답하게 했습니다.")


def agent_intro(models):
    def table():
        ex = {m: " · ".join(f"*{q}*" for k, q in AGENT_EXAMPLES if k == m) for m in (FAST, ANALYSIS)}
        st.markdown(
            "| | ⚡ 빠른 응답 | 🧪 실험 분석 |\n|---|---|---|\n"
            "| **하는 일** | 설정 변경을 제안하거나, 현재 설정 값·마지막 실행 결과로 바로 답함 "
            "| 조건을 바꾼 실험을 계획해 시뮬레이션을 여러 번 돌리고 결과를 비교해 답함 (필요하면 Gurobi와 비교) |\n"
            "| **시뮬레이션 실행** | 새로 돌리지 않음 (*…하고 돌려줘*라고 하면 [적용]을 누를 때 1회 실행) "
            f"| 여러 번 ('현재 설정' + 실험 최대 {agent.MAX_EXPERIMENTS}개, Gurobi 비교는 2회) |\n"
            f"| **예상 시간** | {mode_time(FAST)} | {mode_time(ANALYSIS)} |\n"
            f"| **예시 질문** | {ex[FAST]} · *스테이션 6개로 하고 돌려봐* | {ex[ANALYSIS]} |")
        st.caption("처리 방식은 에이전트(LLM)가 질문을 보고 고르므로 직접 고를 필요가 없습니다. "
                   "시간은 대부분 LLM이 쓰고, 시뮬레이션 자체는 한 번에 1초 안팎입니다.")
    page_header(f"에이전트가 {MODE_BADGE[FAST]} 또는 {MODE_BADGE[ANALYSIS]}으로 처리하고, 설정 변경은 [적용]을 눌러야 반영됩니다.",
                table, details_label="ⓘ 두 처리 방식의 차이")
    if not llm_offline_banner(models, "AI 도우미를 쓸 수 없습니다"):
        banner("이 PC의 로컬 LLM(작은 모델)이라 해석이 틀릴 수 있습니다. 제안된 값과 실행 과정의 표 숫자를 함께 확인하세요.")


def user_bubble(rid, text):
    """오른쪽 정렬 사용자 말풍선 (HTML로 직접 그려 글자 길이에 맞춤)."""
    st.markdown(f'<div class="ag-urow"><div class="ag-ububble">{html.escape(text)}</div></div>', unsafe_allow_html=True)


def agent_meta(rec):
    return (f"{MODE_BADGE[rec['mode']]} :gray[LLM {rec['llm_calls']}회 · 시뮬레이션 {rec['sim_count']}회 · "
            f"{rec['total_time']:.1f}초 · {rec['model']}]")


def agent_proposal(rec):
    """설정 변경 제안 카드: 항목 | 현재 | 변경 후 표 + [적용] [취소]. 적용·취소 후에는 상태만 보여 주고 버튼을 잠금."""
    rid, items = rec["id"], rec.get("proposal") or []
    done = bool(rec.get("applied") or rec.get("canceled"))
    with st.container(border=True, key=f"agprop_{rid}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**📝 설정 변경 제안**" if items else "**▶ 시뮬레이션 실행 요청**")
            if rec.get("applied"):
                st.markdown(f":green-badge[✅ 적용됨 ({rec['applied_at']})]")
            elif rec.get("canceled"):
                st.markdown(f":gray-badge[취소됨 ({rec['canceled']})]")
        if rec.get("reason"):
            st.caption("근거: " + rec["reason"])
        if items:
            cur = "이전" if rec.get("applied") else "현재"
            rows = [{"항목": c["label"], cur: c["old_d"], "변경 후": c["new_d"]} for c in items]
            if any(c.get("note") for c in items):
                for r, c in zip(rows, items):
                    r["참고"] = c.get("note", "")
            df = pd.DataFrame(rows)
            if len(items) > 1 and not done:   # 여러 항목이면 일부만 적용할 수 있게
                df.insert(0, "적용", True)
                st.data_editor(df, key=f"ag_tbl_{rid}", hide_index=True, width="stretch",
                               disabled=[c for c in df.columns if c != "적용"],
                               column_config={"적용": st.column_config.CheckboxColumn("적용", width="small",
                                                                                     help="끄면 그 항목은 빼고 적용합니다")})
            else:
                st.dataframe(df, hide_index=True, width="stretch")
        if rec.get("applied") and len(items) > 1:
            st.caption("반영한 항목: " + ", ".join(rec["applied"]))
        if rec.get("run") and not done:
            st.caption("적용하면 바로 시뮬레이션을 1회 실행합니다.")
        label = ("적용하고 실행" if items else "실행") if rec.get("run") else "적용"
        with st.container(horizontal=True):
            st.button(label, key=f"ag_apply_{rid}", type="primary", disabled=done, on_click=agent_apply, args=(wh_key, rid))
            st.button("취소", key=f"ag_cancel_{rid}", disabled=done, on_click=agent_cancel, args=(rid,))


def agent_message(rec):
    """대화 한 쌍: 오른쪽 사용자 말풍선 + 왼쪽 에이전트 말풍선(배지 → 실행 과정 → 답변 → 제안 카드 → 실행 결과)."""
    rid = rec["id"]
    user_bubble(rid, rec["q"])
    with st.container(key=f"aga_{rid}"):
        if rec.get("error"):
            st.markdown(f":red-badge[⚠️ 오류]  \n{rec['error']}")
            return
        st.markdown(agent_meta(rec))
        if rec["mode"] == ANALYSIS:
            with st.expander("🔧 실행 과정 보기"):
                for j, ev in enumerate(rec["events"]):
                    agent_event(ev, st, f"ag_{rid}_{j}")
        st.markdown(agent_answer(rec))
        if rec.get("proposal") or rec.get("run"):
            agent_proposal(rec)
        if rec.get("run_result"):
            st.markdown(rec["run_result"])


def agent_live(q, rid, model, models):
    """질문 하나를 실행하며 말풍선 맨 위 배지에 진행 상태를 보여 줌. 끝나면 기록(rec)을 돌려줌."""
    user_bubble(rid, q)
    with st.container(key=f"aga_{rid}"):
        head = st.empty()
        head.markdown(":gray-badge[⏳ 해석 중…] :gray[질문을 읽고 처리 방식을 고르는 중입니다]")
        slot = st.empty()
        state = {"mode": FAST, "status": None, "n": 0}

        def show(text):
            head.markdown(f"{MODE_BADGE[state['mode']]} {text}")

        def on_event(ev):
            if ev["type"] == "progress":
                show(f"**시나리오 {ev['i']}/{ev['n']} 실행 중** :gray[· {ev['name']}]")
                return
            state["n"] += 1
            if ev["type"] == "llm" and ev["tool"] in agent.ANALYSIS_TOOLS and state["mode"] == FAST:
                state["mode"] = ANALYSIS          # 분석 도구를 고른 순간부터 '실험 분석'으로 표시
                state["status"] = slot.status("🔧 실행 과정", expanded=True)
            if state["status"] is not None and ev["type"] != "answer":
                agent_event(ev, state["status"], f"live_{rid}_{state['n']}")
            if ev["type"] == "llm":
                if ev["tool"] == "answer":
                    show("답변 정리 중…")
                elif state["mode"] == ANALYSIS:
                    show(TOOL_NOW.get(ev["tool"], f"`{ev['tool']}` 실행 중…"))
                else:
                    show("처리 중…")
            elif ev["type"] == "tool" and state["mode"] == ANALYSIS:
                show("🤔 결과를 보고 다음 단계를 정하는 중…")

        hist = [(r["q"], r["answer"]) for r in st.session_state.get("agent_log", []) if not r.get("error")]
        sim = st.session_state.get("sim")
        last_kpi = dict(sim["res"]["kpi"]) if sim and sim["wh"] == wh_key else None
        try:
            r = agent.run_agent(wt, q, params, policies, model, history=hist, on_event=on_event, last_kpi=last_kpi)
        except RuntimeError as e:
            head.markdown(":red-badge[⚠️ 오류]")
            return {"id": rid, "q": q, "error": str(e)}
        return {"id": rid, "q": q, "answer": r["answer"], "events": r["events"], "model": model,
                "proposal": r["proposal_text"], "reason": (r["proposal"] or {}).get("reason", ""),
                "run": r["run"], "fast_path": r["fast_path"], "mode": agent.response_mode(r["events"]),
                **{k: r[k] for k in ("llm_calls", "llm_time", "sim_count", "sim_time", "total_time")}}


def _agent_chip(key):
    """예시 칩을 누르면 그 문장을 질문으로 보내고 칩 선택은 바로 풂."""
    if st.session_state.get(key):
        st.session_state["agent_q"] = st.session_state[key]
    st.session_state[key] = None


def llm_dot(models, model):
    """모델 선택 옆 연결 상태 점: 초록 = 연결·모델 있음, 빨강 = 모델 없음, 회색 = 서버 연결 안 됨 (상세는 툴팁)."""
    if models is None:
        c, tip = "off", f"로컬 LLM 서버(Ollama, {assistant.DEFAULT_URL})에 연결할 수 없습니다."
    elif model not in models:
        c, tip = "bad", f"Ollama에 {model} 모델이 없습니다 (ollama pull {model})."
    else:
        c, tip = "ok", f"로컬 LLM 연결됨 · {model}"
    label = {"ok": "연결됨", "bad": "모델 없음", "off": "연결 안 됨"}[c]
    st.markdown(f'<span class="llm-dot {c}" title="{html.escape(tip)}"><i></i>{label}</span>', unsafe_allow_html=True,
                width="content")


def llm_offline_banner(models, where):
    """로컬 LLM 서버에 연결할 수 없거나 모델이 없을 때의 경고 배너 (AI 도우미·AI 해설)."""
    if models is None:
        banner(f"로컬 LLM 서버(Ollama)에 연결할 수 없어 {where}. Ollama(https://ollama.com)를 설치·실행하고 "
               f"`ollama pull {assistant.DEFAULT_MODEL}`으로 모델을 받아 주세요 (주소: {assistant.DEFAULT_URL}, "
               "환경변수 WSIM_OLLAMA_URL로 바꿀 수 있음).", "warn")
        return True
    if not models:
        banner(f"Ollama에 설치된 모델이 없어 {where}. `ollama pull {assistant.DEFAULT_MODEL}`을 실행해 주세요.", "warn")
        return True
    return False


def agent_ui():
    models = assistant.list_models()
    agent_intro(models)

    # '적용하고 실행'을 누른 직후: 바뀐 설정으로 실행하고 결과를 그 답변 아래에 남김
    run_rid = st.session_state.pop("agent_run", None)
    if run_rid:
        rec = _agent_rec(run_rid)
        if rec is not None:
            if layout_err:
                rec["run_result"] = "입력값에 문제가 있어 실행하지 못했습니다. 창고 설정을 확인해 주세요."
            else:
                r = run_sim(prefix="AI 에이전트 실행")
                rec["run_result"] = (f"시뮬레이션을 실행했습니다 ({r['wall_time_s']:.1f}초). 시나리오 비교 페이지의 "
                                     f"**'{st.session_state['sim']['name']}'**에서 자세히 볼 수 있습니다.\n\n"
                                     + kpi_lines(r["kpi"]))

    with st.container(border=True, key="agent_card"):
        with st.container(horizontal=True, vertical_alignment="center", key="agent_head"):
            st.markdown("**💬 대화**")
            st.space("stretch")
            model = st.selectbox("모델", models or [assistant.DEFAULT_MODEL], key="agent_model", disabled=not models,
                                 index=(models.index(assistant.DEFAULT_MODEL) if models and assistant.DEFAULT_MODEL in models else 0),
                                 label_visibility="collapsed", width=180,
                                 help="처음 요청은 모델을 메모리에 올리느라 10~40초 더 걸립니다.")
            llm_dot(models, model)
            st.button("대화 지우기", key="agent_clear", type="tertiary",
                      on_click=lambda: st.session_state.pop("agent_log", None))
        log = st.session_state.get("agent_log", [])
        box = st.container(height=560, border=False, key="agent_scroll", autoscroll=True)
        empty = box.empty()
        if not log and not st.session_state.get("agent_q"):
            with empty.container():
                st.markdown("#### 무엇을 도와드릴까요?")
                st.caption("아래 예시를 누르거나 직접 입력하세요.")
                for m in (FAST, ANALYSIS):
                    st.markdown(MODE_BADGE[m])
                    cols = st.columns(2)
                    for j, i in enumerate([i for i, (k, _) in enumerate(AGENT_EXAMPLES) if k == m]):
                        q = AGENT_EXAMPLES[i][1]
                        cols[j].button(f"{'⚡' if m == FAST else '🧪'} {q}", key=f"agent_ex_{i}", width="stretch",
                                       disabled=not models, on_click=lambda q=q: st.session_state.__setitem__("agent_q", q))
        else:
            with box:
                for rec in log:
                    agent_message(rec)
            with st.container(horizontal=True, vertical_alignment="center", gap="small", key="agent_chips"):
                for m in (FAST, ANALYSIS):
                    ck = f"agent_chip_{'fast' if m == FAST else 'exp'}"
                    st.markdown(MODE_BADGE[m])
                    st.pills(m, [q for k, q in AGENT_EXAMPLES if k == m], key=ck, label_visibility="collapsed",
                             disabled=not models, on_change=_agent_chip, args=(ck,))
        q = st.chat_input("질문을 입력하세요 — 예: AMR 3대 더 늘려줘 / AMR 몇 대가 적정이야?", key="agent_input",
                          disabled=not models) or st.session_state.pop("agent_q", None)
    if q and models:
        empty.empty()   # 첫 질문이면 빈 화면 안내(큰 예시 버튼)를 치움
        with box:
            rec = agent_live(q, uuid.uuid4().hex[:8], model, models)
        st.session_state.setdefault("agent_log", []).append(rec)
        st.rerun()


if PAGE == "chat":
    agent_ui()

if layout_err and PAGE in ("sim", "opt", "cmp"):
    if PAGE != "sim":
        page_header()
    st.error("입력값을 확인해 주세요:\n\n" + layout_err)
    st.button("창고 설정에서 고치기 →", on_click=go_page, args=("wh",))
    st.stop()


# ===================================================================== 2. 동적 시뮬레이션 결과 (규칙·최적화 페이지 공용)
# 화면 순서: 결론(한 줄 요약·판정) → 핵심 KPI → 비교 → 시각화 → 상세
KPI_CARDS = [summary.THROUGHPUT, summary.CYCLE, summary.P95, summary.AMR_UTIL, summary.STATION_UTIL, summary.BACKLOG_END]


def result_kpis(res, sp, kp="kpi"):
    """핵심 KPI 카드 6개 (3개씩 2줄, 높이 통일). 라벨 끝 ↑↓○ = 좋은 방향, ⓘ = 정의.
    처리량 카드에는 이름이 다른 두 비율을 구분해 씀: 도착 대비 처리율 / 설정 주문량 대비 처리량."""
    k = res["kpi"]
    ratio, nom = summary.throughput_ratio(k, sp, res), summary.nominal_ratio(k, sp)
    with st.container(key=f"kpicards_{kp}"):
        for row in (KPI_CARDS[:3], KPI_CARDS[3:]):
            for col, name in zip(st.columns(3), row):
                tip = summary.kpi_help(name)
                kw = {}
                if name == summary.THROUGHPUT and ratio is not None:
                    kw = dict(delta=f"도착 대비 처리율 {ratio:.1f}%", delta_color="off", delta_arrow="off")
                    tip += (f"\n\n· 도착 대비 처리율 {ratio:.1f}% = {summary.KPI_INFO[summary.RATIO][0]}"
                            + (f"\n\n· 설정 주문량 대비 처리량 {nom:.1f}% = {summary.KPI_INFO[summary.NOMINAL_RATIO][0]}" if nom else ""))
                    if ratio > 100:
                        tip += "\n\n100%를 넘는 이유: 워밍업 중에 쌓인 주문을 KPI 구간에 처리한 몫이 분자에 들어갔기 때문입니다."
                col.metric(f"{name} {summary.DIR_ICON[summary.direction(name)]}", summary.fmt_kpi(name, k.get(name)), help=tip, **kw)
    st.caption("↑ 높을수록 좋음 · ↓ 낮을수록 좋음 · ○ 방향 없음 (가동률 85%는 병목 경고선이지 목표가 아님) · 각 카드의 ⓘ에 정의")


SAT_TONE = {"안정": "green", "포화 의심": "orange", "포화": "red"}


def verdict_badges(res, sp):
    """판정 줄: 포화(안정/포화 의심/포화) · 병목(여유/AMR/스테이션) 배지 + 도착 대비 처리율. 판정 규칙은 ⓘ."""
    sd = summary.saturation_detail(res, sp)
    bn = summary.bottleneck(res["kpi"])
    st.markdown(f"**판정** :{SAT_TONE[sd['label']]}-badge[{sd['label']}] "
                f":{'green' if bn == '여유' else 'orange'}-badge[{'여유' if bn == '여유' else '병목: ' + bn}] "
                f":gray[{sd['reason']}]",
                help=f"결과를 읽어 계산한 판단 지표(wsim/summary.py). 병목 = 평균 가동률 {summary.BUSY:g}% 이상인 자원, "
                     f"포화 = 도착 대비 처리율 {summary.RATIO_SATURATED:g}% 미만 또는 대기 주문 계속 증가, "
                     f"안정 = 처리율 {summary.RATIO_STABLE:g}% 이상이고 증가 조짐 없음")


def result_solver(res, kp):
    """솔버 요약 카드 4개 + 모델별 기록(접힘). 솔버를 쓰지 않았으면 아무것도 그리지 않음."""
    ss = summary.solver_summary(res.get("solver_stats"))
    if not ss:
        return
    st.markdown("##### 솔버 요약")
    c = st.columns(4)
    c[0].metric("풀이 횟수", fmt(ss["풀이 횟수"]))
    c[1].metric("평균 · 최대 풀이 시간", f"{ss['평균 풀이 시간 (ms)']:.1f} · {ss['최대 풀이 시간 (ms)']:.0f} ms")
    c[2].metric("시간 제한 도달 비율", f"{ss['시간 제한 도달 비율 (%)']:.1f}%",
                help="시간 제한 안에 최적을 증명하지 못하고 그때까지의 최선해를 쓴 결정 시점의 비율")
    c[3].metric("규칙 대체 횟수", fmt(ss["규칙 대체 횟수"]),
                help="Gurobi가 실패하거나 라이선스 한도를 넘어 휴리스틱으로 대신 푼 결정 시점 수")
    with st.expander("솔버 실행 기록 (모델별 실제 크기·풀이 시간)"):
        st.dataframe(pd.DataFrame(res["solver_stats"]).round(2), hide_index=True, width="stretch", key=f"{kp}_solv")
        if GSTAT.get("restricted"):
            st.caption(f"제한 라이선스 한도: 변수·제약 각 {RESTRICTED_LIMIT:,}개")


def result_replay(res, sp, kp, anim):
    if not (anim and hasattr(api, "replay_html") and "segs" in res):
        return
    st.subheader("AMR 움직임 재생")
    T_min = float(sp["sim_minutes"])
    w0 = float(sp["warmup_minutes"])
    rp = st.slider("재생 구간(분)", 0.0, T_min, (w0, min(T_min, w0 + 15.0)), step=0.5, key=f"{kp}_replay",
                   help="이 구간의 AMR·Pod 움직임을 재생합니다. 구간을 바꾸면 재생이 처음부터 다시 시작됩니다.")
    mode = "2D"
    if hasattr(api, "replay_html_3d"):
        mode = st.radio("보기", ["2D", "3D"], horizontal=True, key=f"{kp}_replay_mode",
                        help="3D는 Three.js로 그린 입체 보기입니다(인터넷 연결 필요). 같은 시뮬레이션 기록을 재생합니다.")
    if rp[1] > rp[0]:
        make = api.replay_html_3d if mode == "3D" else api.replay_html
        st.iframe(make(res, rp[0] * 60, rp[1] * 60), height=api.REPLAY_HEIGHT)
    else:
        st.warning("재생 구간의 끝이 시작보다 뒤여야 합니다.")


def result_charts(res, sp, kp):
    """운영 상태: 시간대별 상태(1분 이동평균, 원본은 토글) + 시간당 완료 주문(따로 작은 그림), 스테이션별 가동률,
    AMR 상태 비율, AMR 가동률 분포 한 줄."""
    raw = st.toggle("원본 보기 (이동평균 끄기)", key=f"{kp}_raw", help="기본은 1분 이동평균 선입니다. 범례를 누르면 시리즈를 켜고 끌 수 있습니다.")
    st.plotly_chart(viz.timeseries_figure(res["samples"], warmup_min=float(sp["warmup_minutes"]), smooth=not raw),
                    width="stretch", key=f"{kp}_ts")
    st.plotly_chart(viz.completion_rate_figure(res["completions"], float(sp["sim_minutes"]),
                                               warmup_min=float(sp["warmup_minutes"])), width="stretch", key=f"{kp}_done")
    g1, g2 = st.columns(2)
    g1.plotly_chart(viz.bar_figure(res["station_util"], "WS", "스테이션별 가동률", "#31a354", height=300,
                                   busy=summary.BUSY), width="stretch", key=f"{kp}_su")
    g2.plotly_chart(viz.state_share_bars(res["state_share"]), width="stretch", key=f"{kp}_share")
    ru = np.asarray(res["robot_util"], dtype=float)
    if ru.size:
        st.markdown(f"**AMR 가동률** 최소 {ru.min():.1f}% · 평균 {ru.mean():.1f}% · 최대 {ru.max():.1f}% · "
                    f"표준편차 {ru.std():.1f}%p  \n"
                    f":gray[AMR {ru.size}대의 가동률 분포. 표준편차가 크면 일이 일부 AMR에 몰린 것입니다. 대수별 막대는 상세 결과에 있습니다.]")


def result_detail(sim, kp, nested=False):
    """상세: AMR별 가동률, 간트차트, Pod 위치 변화, 전체 KPI 표·JSON. nested=True면 바깥 expander 안이라 제목만 씀."""
    res, sp = sim["res"], sim["params"]
    k = res["kpi"]
    box = st.container() if nested else st.expander("상세 결과 — AMR별 가동률 · 간트차트 · Pod 위치 · 전체 KPI 표")
    with box:
        st.plotly_chart(viz.bar_figure(res["robot_util"], "AMR ", "AMR별 가동률", busy=summary.BUSY),
                        width="stretch", key=f"{kp}_ru")
        st.markdown("**AMR 간트차트**")
        T = float(sp["sim_minutes"])
        start = float(sp["warmup_minutes"])
        rng_sel = st.slider("구간(분)", 0.0, T, (start, min(T, start + 5.0)), step=0.5, key=f"{kp}_gantt_rng")
        st.plotly_chart(viz.gantt_figure(res["gantt"], rng_sel[0], rng_sel[1], len(res["robot_util"])),
                        width="stretch", key=f"{kp}_gantt")
        if len(res["robot_util"]) > 30:
            st.caption("AMR이 많아 처음 30대만 표시합니다.")

        if sim["policies"].get("pod_return") != "home":
            st.markdown("**Pod 위치 변화**")
            st.caption("색이 진한(회전율 높은) pod가 시간이 지나며 스테이션 쪽으로 모이는지 보세요.")
            p1, p2 = st.columns(2)
            p1.plotly_chart(viz.layout_figure(res["layout"], title="시작 시점", show_robots=False, height=460),
                            width="stretch", config=LAYOUT_CONFIG, key=f"{kp}_pod0")
            p2.plotly_chart(viz.layout_figure(res["layout"], res["final_pod_slot"], title="종료 시점 (운반 중 pod 제외)",
                                              show_robots=False, height=460), width="stretch", config=LAYOUT_CONFIG,
                            key=f"{kp}_pod1")
        if res["samples"] and "Pod 평균 거리(칸)" in res["samples"][0]:
            s0, s1 = res["samples"][0], res["samples"][-1]
            c1, c2 = st.columns([2, 1])
            c1.plotly_chart(viz.pod_distance_figure(res["samples"]), width="stretch", key=f"{kp}_pdist")
            for col_ in ("회전율 가중 Pod 평균 거리(칸)", "Pod 평균 거리(칸)"):
                a0, a1 = float(s0[col_]), float(s1[col_])
                pct = 100.0 * (a1 - a0) / abs(a0) if a0 else 0.0
                c2.metric(col_.replace("(칸)", " (칸)"), fmt(a1, 2), help="시작 대비 변화. ±1% 이내면 '변화 없음'(회색)",
                          **delta_args(pct, "%", "시작", "inverse") if abs(pct) >= 1.0 else
                          dict(delta="변화 없음 (vs 시작)", delta_color="off", delta_arrow="off"))
            c2.caption("보관 중인 pod(운반 중 제외)에서 가장 가까운 스테이션까지의 거리. 회전율 가중은 자주 쓰이는 pod에 "
                       "무게를 둔 평균이라, 반납 정책이 잘 작동하면 시간이 갈수록 줄어듭니다. 줄어들수록 좋음(초록).")

        st.markdown("**전체 KPI 표**")
        verdict_badges(res, sp)
        rows = summary.kpi_rows(k, sim["policies"], None)
        kdf = pd.DataFrame([(summary.display_name(a), summary.fmt_kpi(a, b)) for a, b in rows], columns=["KPI", "값"])
        st.dataframe(kdf, hide_index=True, width="stretch", key=f"{kp}_kpi", height="content")
        st.caption("'길 비키기 대기 비율'과 '교착 해소 횟수'는 경로 정책이 예약 기반일 때만 표시합니다. "
                   "비율은 소수 1자리, 시간은 소수 2자리입니다.")


def run_replay(kind):
    """실행 탭(③ 실행 아래 ④ 결과 카드): 이 탭에서 실행한 시나리오 이름 목록 → 고른 시나리오의 AMR 움직임 재생기.
    새로 실행하면 그 시나리오가 자동으로 골라짐(save_scenario가 replay_pick_{kind}를 설정)."""
    saved = st.session_state.get("scenarios", {}).get(wh_key, {})
    names = [n for n, v in saved.items() if v["kind"] == kind]
    if not names:
        st.caption("실행하면 여기에 시나리오 이름이 쌓이고, 이름을 고르면 그 실행의 AMR 움직임 재생기가 나옵니다. "
                   "KPI·그래프 등 전체 결과는 시나리오 비교 페이지에서 봅니다.")
        return
    key = f"replay_pick_{kind}"
    if st.session_state.get(key) is not None and st.session_state[key] not in names:   # 지운 시나리오면 선택 해제
        st.session_state[key] = None                  # (None = 사용자가 다시 눌러 닫은 상태는 그대로 둠)
    with st.container(border=True):
        st.markdown("##### 🎬 AMR 움직임 재생할 시나리오")
        pick = st.pills("움직임 재생할 시나리오", names, key=key, selection_mode="single", label_visibility="collapsed")
        if not pick:
            st.caption("시나리오 이름을 고르면 그 실행의 AMR 움직임 재생기가 나옵니다.")
            return
        rec = saved[pick]
        st.caption(f"**'{pick}'** ({rec['time']} 실행)의 AMR 움직임입니다. 재생 구간·2D/3D를 바꿔 볼 수 있습니다.")
        result_replay(rec["sim"]["res"], rec["sim"]["params"], f"run_{rec['id']}", True)


if PAGE == "sim":
    with sim_box:   # ③ 실행 버튼: 레이아웃이 만들어진 뒤 여기서 실행하고, 결과는 ④ 결과 카드와 시나리오 비교 페이지에서 봄
        if sim_clicked:
            if sim_reps == 1:
                bar = st.progress(0.15, text=f"시드 1/1 · 시뮬레이션 실행 중… ({run_summary(params)})")
                run_sim(name=scn_name)
            else:   # 시드를 시작 시드, +1, …로 바꿔 반복: 첫 시드 결과(움직임 재생·상세용) + 시드별 KPI를 시나리오 하나로
                seed0, runs = int(params["seed"]), []
                bar = st.progress(0.0, text="반복 실행 준비 중…")
                for i in range(sim_reps):
                    bar.progress(i / sim_reps, text=f"시드 {i + 1}/{sim_reps} (seed={seed0 + i}) · 시뮬레이션 실행 중…")
                    p_i = dict(params, seed=seed0 + i)
                    r = run_sim(p_i, save=False) if i == 0 else api.run_simulation(p_i, policies)
                    runs.append({**r["kpi"], **summary.extras(r, p_i)})
                save_scenario(st.session_state["sim"], scn_name, "sim", True, "시뮬레이션",
                              reps={"seeds": [seed0 + i for i in range(sim_reps)], "runs": runs})
            bar.empty()
            st.session_state["sim_replay_open"] = True
            st.rerun()   # 저장한 이름이 이름 칸 안내('다음 이름')와 결과 카드에 바로 반영되도록 다시 그림
if PAGE == "sim":
    with sim_result_box:
        result_card("sim", 4, sim_cards)


# ===================================================================== 3. 최적화 시뮬레이션 (Gurobi)
MAIN_KPIS = ["처리량 (주문/시간)", "처리량 (라인/시간)", "평균 주문 사이클 타임 (분)", "P95 주문 사이클 타임 (분)",
             "AMR 평균 가동률 (%)", "스테이션 평균 가동률 (%)", "Pod 방문당 피킹 라인 수", "AMR 1대당 주행거리 (m/시간)",
             "빈차 주행 비율 (%)", "의사결정 평균 계산시간 (ms)"]
VERDICT_BG = {"좋아짐": "background-color: #e8f7ee", "나빠짐": "background-color: #fdecec",
              "차이 불분명": "background-color: #fff7e6"}


def rule_base(op, opol):
    """최적화 실행 설정 → 같은 조건의 규칙 기반 설정 (Gurobi 정책 자리는 시뮬레이션 탭의 규칙)."""
    bp = {k: v for k, v in op.items() if k in params}
    bpol = {dk: (policies[dk] if wt.decisions[dk].policies[v].requires_gurobi else v) for dk, v in opol.items()}
    return bp, bpol


def run_sig(p, pol):
    return json.dumps([p, pol], sort_keys=True, default=str)


def _num(v, d=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.{d}f}" if isinstance(v, (float, np.floating)) else (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))


def single_table(rsim, osim):
    """규칙 1회 vs 최적화 1회: 값·차이(%)·판정. 처리율·병목·포화 판정 행 포함. 표시용 문자열 표."""
    rk, ok = dict(rsim["res"]["kpi"]), dict(osim["res"]["kpi"])
    rk.update(summary.extras(rsim["res"], rsim["params"]))
    ok.update(summary.extras(osim["res"], osim["params"]))
    rows = []
    for m in [summary.RATIO] + MAIN_KPIS:
        a, b = rk.get(m), ok.get(m)
        if a is None and b is None:
            continue
        num = isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)) and a
        rows.append({"KPI": m, "규칙 기반": _num(a), "최적화": _num(b),
                     "차이 (%)": f"{(b - a) / abs(a) * 100:+.1f}" if num else "—", "판정": summary.judge(m, a, b)})
    for m in (summary.BOTTLENECK, summary.SATURATION):
        rows.append({"KPI": m, "규칙 기반": rk.get(m, "—"), "최적화": ok.get(m, "—"), "차이 (%)": "—", "판정": "—"})
    return pd.DataFrame(rows)


def multi_table(m):
    """여러 시드: 규칙 평균 ± 표준편차 / 최적화 평균 ± 표준편차 / 평균 차이(%) / 판정."""
    rows = []
    for k in [summary.RATIO] + MAIN_KPIS:
        ra = np.array([x.get(k) for x in m["rule"] if isinstance(x.get(k), (int, float, np.number))], dtype=float)
        oa = np.array([x.get(k) for x in m["opt"] if isinstance(x.get(k), (int, float, np.number))], dtype=float)
        if not ra.size or not oa.size:
            continue
        mr, mo = ra.mean(), oa.mean()
        sr = ra.std(ddof=1) if ra.size > 1 else 0.0
        so = oa.std(ddof=1) if oa.size > 1 else 0.0
        rows.append({"KPI": k, "규칙 평균 ± 표준편차": f"{mr:,.2f} ± {sr:,.2f}", "최적화 평균 ± 표준편차": f"{mo:,.2f} ± {so:,.2f}",
                     "평균 차이 (%)": f"{(mo - mr) / abs(mr) * 100:+.1f}" if mr else "—",
                     "판정": summary.judge(k, mr, mo, spread=sr + so)})
    for k in (summary.BOTTLENECK, summary.SATURATION):
        rv, ov = [x.get(k, "—") for x in m["rule"]], [x.get(k, "—") for x in m["opt"]]
        rows.append({"KPI": k + " (가장 많이 나온 값)", "규칙 평균 ± 표준편차": f"{summary.mode(rv)} ({rv.count(summary.mode(rv))}/{len(rv)})",
                     "최적화 평균 ± 표준편차": f"{summary.mode(ov)} ({ov.count(summary.mode(ov))}/{len(ov)})",
                     "평균 차이 (%)": "—", "판정": "—"})
    return pd.DataFrame(rows)


def style_verdict(df):
    """판정 열 색: 좋아짐 = 연한 초록, 나빠짐 = 연한 빨강, 차이 불분명 = 연한 주황."""
    return df.style.map(lambda v: VERDICT_BG.get(v, ""), subset=["판정"])


def run_opt_multi(op, opol, reps, name, anim):
    """시드를 바꿔 규칙 기반·최적화를 각각 reps번 실행하고, 첫 시드 최적화 결과(움직임 재생·상세용)와
    반복 비교 자료(multi)를 시나리오 하나로 저장."""
    bp, bpol = rule_base(op, opol)
    seed0 = int(op.get("seed", 0))
    bar = st.progress(0.0, text="반복 실행 준비 중...")
    rule, opt, total, calls = [], [], 2 * reps, 0
    for i in range(reps):
        sd = seed0 + i
        po, pr = dict(op, seed=sd), dict(bp, seed=sd)
        bar.progress((2 * i) / total, text=f"시드 {i + 1}/{reps} (seed={sd}) · 최적화 실행 중 · 지금까지 솔버 호출 {calls:,}회")
        if i == 0:
            ro = run_sim(po, opol, slot="opt_sim", save=False)
        else:
            ro = api.run_simulation(po, opol)
        calls += solver_totals(ro)[0]
        bar.progress((2 * i + 1) / total, text=f"시드 {i + 1}/{reps} (seed={sd}) · 같은 시드로 규칙 기반 실행 중 · "
                                               f"지금까지 솔버 호출 {calls:,}회")
        rr = api.run_simulation(pr, bpol, layout=layout) if i == 0 else api.run_simulation(pr, bpol)
        opt.append({**ro["kpi"], **summary.extras(ro, po)})
        rule.append({**rr["kpi"], **summary.extras(rr, pr)})
    bar.progress(1.0, text=f"{total}회 실행 완료")
    bar.empty()
    multi = {"sig": run_sig(dict(op, seed=seed0), opol), "seeds": [seed0 + i for i in range(reps)], "rule": rule, "opt": opt}
    st.session_state["opt_multi"] = multi
    save_scenario(st.session_state["opt_sim"], name, "opt", anim, "최적화", multi=multi, base=(bp, bpol))


def rule_match(rec, saved):
    """최적화 시나리오와 같은 조건(rule_base)으로 돌린 규칙 기반 시나리오 이름 (가장 최근). 없으면 None."""
    bp, bpol = rec["base"]
    return next((n for n, v in reversed(list(saved.items()))
                 if v["kind"] == "sim" and v["params"] == bp and v["policies"] == bpol), None)


def opt_compare(name, rec, saved):
    """최적화 시나리오의 '규칙 기반과 비교' 블록. 반복 실행이면 평균 ± 표준편차 표,
    아니면 같은 조건의 규칙 기반 시나리오(없으면 실행 버튼)와 1:1 비교."""
    st.markdown("#### 규칙 기반과 비교")
    multi = rec.get("multi")
    if multi:
        st.dataframe(style_verdict(multi_table(multi)), hide_index=True, width="stretch", key=f"scn_{rec['id']}_multi")
        st.caption(f"시드 {multi['seeds'][0]}~{multi['seeds'][-1]} ({len(multi['seeds'])}회) 반복 · "
                   "같은 시드끼리 규칙 기반과 최적화를 각각 돌린 평균 ± 표준편차입니다. "
                   "평균 차이가 두 표준편차의 합보다 작으면 '차이 불분명'으로 표시합니다. "
                   f"아래 움직임 재생·상세 결과는 첫 번째 시드(seed={multi['seeds'][0]}) 결과만 보여 줍니다.")
        return
    rname = rule_match(rec, saved)
    bp, bpol = rec["base"]
    if rname:
        st.dataframe(style_verdict(single_table(saved[rname]["sim"], rec["sim"])), hide_index=True, width="stretch",
                     key=f"scn_{rec['id']}_cmp")
        st.caption(f"같은 창고·처리 시간·주문(같은 난수 시드)으로 돌린 규칙 기반 시나리오 **'{rname}'**와 비교합니다. "
                   "판정: 좋아짐(초록)·나빠짐(빨강)·같음(차이 1% 미만)·—(가동률처럼 방향이 없는 지표). "
                   "한 번 실행한 결과라 난수 영향이 있으니, 시뮬레이션(Gurobi) 페이지 ③ 실행의 반복 횟수 (시드 수)를 2 이상으로 해서 확인해 보세요.")
    else:
        st.caption("같은 조건으로 돌린 규칙 기반 시나리오가 없습니다. 아래 버튼을 누르면 같은 조건의 규칙 기반 시뮬레이션을 "
                   f"'{name} (규칙 기반)'으로 저장하고 비교표를 보여 줍니다.")
        if st.button("같은 설정으로 규칙 기반 실행", key=f"scn_{rec['id']}_rule"):
            run_sim(bp, bpol, name=f"{name} (규칙 기반)", anim=rec["anim"], view=False)
            st.rerun()


def solver_gauge(p, pol):
    """예상 모델 크기 게이지 한 줄 + 접힌 표. 돌려주는 값: (수준 'none'|'ok'|'warn'|'over', 안내 문장)."""
    rows = api.solver_size_estimate(p, pol, layout)
    if not rows:
        st.caption("최적화할 의사결정을 Gurobi로 고르면 예상 모델 크기를 계산합니다.")
        return "none", ""
    v = max(r["변수 수 (최대)"] for r in rows)
    c = max(r["제약 수 (최대)"] for r in rows)
    typ = max(max(r["변수 수 (보통)"], r["제약 수 (보통)"]) for r in rows)
    lim = RESTRICTED_LIMIT if GSTAT.get("restricted") else None
    if lim is None:
        level, tail, line = "ok", "✅ 정식 라이선스라 크기 제한 없음", f"변수 최대 {v:,} · 제약 최대 {c:,}"
        pct = 0
    else:
        worst = max(v, c)
        pct = min(100, round(100 * worst / lim))
        level = "over" if worst > lim else "warn" if worst >= 0.8 * lim else "ok"
        tail = {"ok": "✅ 제한 라이선스 한도 안", "warn": "⚠️ 한도의 80% 이상",
                "over": "⛔ 평소에도 한도 초과" if typ > lim else "⛔ 붐빌 때 한도 초과 가능"}[level]
        line = f"변수 최대 {v:,} / {lim:,} · 제약 최대 {c:,} / {lim:,}"
    st.markdown(f'<div class="gauge {level}"><div class="gauge-text"><b>예상 모델 크기</b> {line} &nbsp;{tail}</div>'
                f'<div class="gauge-bar"><span style="width:{max(pct, 2)}%"></span></div></div>', unsafe_allow_html=True)
    if level == "over":
        st.caption("넘는 결정 시점은 규칙으로 대신 풀리고 경고가 남습니다. AMR·스테이션 수나 스테이션당 주문 수를 줄이거나 학술 라이선스를 쓰세요.")
    with st.expander("예상 모델 크기 표 (결정 시점 하나에서 Gurobi가 푸는 모델)"):
        st.caption("보통 = 스테이션 주문 슬롯이 꽉 찬 평소 상황 · 최대 = 후보가 모두 겹치거나 모든 AMR이 한꺼번에 쉬는 경우. "
                   "실제 크기는 실행 후 '솔버 실행 기록'에서 확인합니다.")
        for r in rows:
            mx, ty = max(r["변수 수 (최대)"], r["제약 수 (최대)"]), max(r["변수 수 (보통)"], r["제약 수 (보통)"])
            r["제한 라이선스"] = ("해당 없음" if lim is None else "초과" if ty > lim else
                               "붐빌 때 초과 가능" if mx > lim else "한도 안")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="opt_est")
    return level, tail


def solver_totals(res):
    """솔버 실행 기록 합계: 호출 수, 호출당 평균 풀이 시간(ms), 시간 제한 도달, 규칙 대체."""
    ss = res.get("solver_stats") or []
    n = sum(int(s["풀이 횟수"]) for s in ss)
    avg = sum(float(s["평균 풀이 시간 (ms)"]) * int(s["풀이 횟수"]) for s in ss) / n if n else None
    return n, avg, sum(int(s["시간 제한 도달"]) for s in ss), sum(int(s["실패(대체 정책 사용)"]) for s in ss)


def opt_cards(name, rec, saved):
    """🎯 최적화 결과 지표: 처리량·리드타임·이동거리(반복이면 시드 평균, 규칙 대비) + 솔버 평균 풀이 시간."""
    res, multi = rec["sim"]["res"], rec.get("multi")
    rname = None if multi else rule_match(rec, saved)

    def avg(rows, k):
        xs = [x[k] for x in rows if _ok(x.get(k))]
        return float(np.mean(xs)) if xs else None
    if multi:
        kpi = {k: avg(multi["opt"], k) for k, *_ in CORE_CARDS}
        ref = {k: avg(multi["rule"], k) for k, *_ in CORE_CARDS}
    else:
        kpi, ref = res["kpi"], (saved[rname]["kpi"] if rname else None)
    items = core_cards(kpi, ref, "규칙", f" · 시드 {len(multi['opt'])}개 평균" if multi else "")
    n, avg_ms, hit, fail = solver_totals(res)
    items.append(dict(label="솔버 평균 풀이 시간 (ms)", value=fmt(avg_ms, 1),
                      help="결정 시점에 Gurobi를 한 번 부를 때 걸린 평균 시간 (첫 번째 시드 기준)"))
    note = f"솔버 호출 {n:,}회 · 시간 제한 도달 {hit:,}회 · 규칙으로 대체 {fail:,}회"
    if multi:
        note += f" · 처리량·리드타임·이동거리는 시드 {len(multi['opt'])}개 평균, 차이는 같은 시드의 규칙 기반 평균 대비"
    elif rname:
        note += f" · 차이는 같은 조건의 규칙 기반 시나리오 '{rname}' 대비"
    else:
        note += " · 규칙 기반과의 비교표는 시나리오 비교에서 볼 수 있습니다"
    return items, note


OPT_DETAILS = ("- 주문이 계속 들어오는 **동적 시뮬레이션**입니다. 결정 시점(유휴 AMR·새 라인 발생, 또는 재최적화 주기)마다 "
               "그 순간의 하위 문제를 Gurobi MILP로 최적으로 풉니다.\n"
               "- 그래서 **결정 시점별 최적**이지 하루 전체의 최적은 아닙니다.\n"
               "- 창고 설정·처리 시간·주문, 그리고 여기서 고르지 않은 의사결정은 시뮬레이션(Heuristic) 페이지 설정을 그대로 씁니다.\n"
               "- 실행 결과는 시나리오 비교 페이지에 저장되고, 같은 조건의 규칙 기반 결과와 비교할 수 있습니다.")


if PAGE == "opt":
    page_header("고르지 않은 의사결정은 시뮬레이션(Heuristic) 페이지의 규칙을 그대로 씁니다.", OPT_DETAILS)
    if not GSTAT["available"]:
        banner(f"**Gurobi를 쓸 수 없습니다.** {GSTAT['message']} 이 페이지의 실행 버튼은 꺼져 있고, "
               "시뮬레이션(Heuristic) 페이지의 규칙 기반 시뮬레이션은 정상 동작합니다.", "error")
    run_message("opt")
    opt_decs = [(dk, d) for dk, d in wt.decisions.items() if any(q.requires_gurobi for q in d.policies.values())]
    opt_pol, opt_params = dict(policies), dict(params)
    if not opt_decs:
        st.info("이 창고 타입에는 아직 최적화 정책이 없습니다.")
    else:
        with eq_row("opt_steps"):
            with step_card(1, "최적화할 의사결정", "opt_step1"):
                for dk, d in opt_decs:
                    gnames = [n for n, q in d.policies.items() if q.requires_gurobi]
                    okey = f"{wh_key}:opt:{dk}"
                    if st.session_state.get(okey) not in ["__rule__"] + gnames:
                        st.session_state[okey] = gnames[0]
                    cur = st.session_state[okey]
                    rule_lbl = d.policies[policies[dk]].label
                    badge = BADGE["rule"] if cur == "__rule__" else BADGE["gurobi"]
                    if cur != "__rule__" and d.policies[cur].demo:
                        badge += " " + BADGE["demo"]
                    tip = policy_tip(d.description, "고른 의사결정만 결정 시점마다 Gurobi로 풀고, 나머지는 규칙을 씁니다.",
                                     [(f"규칙 그대로 ({rule_lbl})", "시뮬레이션(Heuristic) 페이지에서 고른 규칙을 그대로 씁니다.")]
                                     + [(d.policies[n].label, d.policies[n].description) for n in gnames])
                    choice = st.selectbox(
                        f"{d.label} {badge}", ["__rule__"] + gnames, key=okey, help=tip,
                        format_func=lambda n, d=d, rl=rule_lbl: (f"규칙 그대로 ({rl})" if n == "__rule__"
                                                                 else d.policies[n].label + (" · 데모" if d.policies[n].demo else "")))
                    if choice != "__rule__":
                        opt_pol[dk] = choice
                        st.caption(first_sentence(d.policies[choice].description))
                    else:
                        st.caption(f"시뮬레이션(Heuristic) 페이지의 규칙({rule_lbl})을 씁니다.")
            n_opt = sum(opt_pol[dk] != policies[dk] for dk, _ in opt_decs)
            with step_card(2, "솔버 설정", "opt_step2"):
                if GSTAT["available"]:
                    lic = (f" · 제한 라이선스: 변수·제약 {RESTRICTED_LIMIT:,}개 이하" if GSTAT.get("restricted")
                           else " · 정식 라이선스")
                    st.markdown(f'<div class="gstat ok"><i></i>Gurobi {GSTAT["version"]} 사용 가능{lic}</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="gstat bad" title="{html.escape(GSTAT["message"])}"><i></i>Gurobi 사용 불가</div>',
                                unsafe_allow_html=True)
                sps = [p for p in wt.params if p.group == wt.solver_group]
                if n_opt:
                    for c, p in zip(st.columns(len(sps)), sps):
                        with c:
                            opt_params[p.key] = param_widget(p, rich=True)
                            param_note(p, opt_params[p.key])
                    if GSTAT["available"]:
                        gauge_level, gauge_tail = solver_gauge(opt_params, opt_pol)
                    else:   # 라이선스 한도를 알 수 없으므로 모델 크기 게이지는 그리지 않음
                        gauge_level, gauge_tail = None, ""
                else:   # 쓰이지 않는 입력: 고르는 옵션이 다른 카드(①)에 있으므로 숨김
                    for p in sps:
                        opt_params[p.key] = param_value(p)
                    gauge_level, gauge_tail = None, ""
                    st.caption("① 에서 의사결정을 하나 이상 Gurobi로 고르면 솔버 설정이 나옵니다.")

        with step_card(3, "실행", "opt_step3"):
            opt_name = scenario_name_input("opt", "opt_scn2", opt_params, opt_pol)
            opt_reps = run_settings("opt", "opt_reps", REPS_HELP + "\n\n2 이상이면 같은 시드로 규칙 기반도 함께 돌려 "
                                                              "평균 ± 표준편차로 비교하므로 실행 시간이 그만큼 더 늘어납니다.", opt_params)
            opt_clicked = run_button(f"▶ 최적화 시뮬레이션 실행 (의사결정 {n_opt}개 · 반복 {opt_reps}회)", "opt_run",
                                     disabled=n_opt == 0 or not GSTAT["available"])
            if not GSTAT["available"]:
                st.caption("Gurobi를 쓸 수 없어 실행할 수 없습니다 (위 안내 참고).")
            elif n_opt == 0:
                st.caption("① 에서 의사결정을 하나 이상 Gurobi로 골라 주세요.")
            elif gauge_level == "warn":
                st.markdown(f":orange-badge[{gauge_tail}] :gray[모델 크기를 확인하세요]")
            elif gauge_level == "over":
                st.markdown(f":red-badge[{gauge_tail}] :gray[넘는 시점은 규칙으로 대체됩니다]")
            if opt_clicked:
                if opt_reps == 1:
                    st.session_state.pop("opt_multi", None)
                    bar = st.progress(0.1, text="시드 1/1 · 최적화 시뮬레이션 실행 중… (결정 시점마다 Gurobi 호출)")
                    run_sim(opt_params, opt_pol, slot="opt_sim", name=opt_name, kind="opt",
                            prefix="최적화", base=rule_base(opt_params, opt_pol))
                    bar.empty()
                else:
                    run_opt_multi(opt_params, opt_pol, opt_reps, opt_name, True)
                st.session_state["opt_replay_open"] = True
                st.rerun()   # 저장한 이름이 이름 칸 안내('다음 이름')와 결과 카드에 바로 반영되도록 다시 그림
        result_card("opt", 4, opt_cards)



# ===================================================================== 4. 시나리오 비교
# 목록 하나 → 1개 체크 [결과 보기] / 2~5개 체크 [비교하기]. AI 해설(로컬 LLM)은 표·차트를 다 그린 뒤 맨 마지막에 씀
# (AI_JOBS에 모아 두었다가 탭 끝에서 실행). 한 번 쓴 해설은 시나리오(또는 비교 조합)에 저장해 다시 부르지 않음.
MAX_COMPARE = 5
AI_JOBS = []        # 이번 화면에서 맨 마지막에 쓸 AI 해설 [(자리 표시, 함수)]


def scn_saved():
    return st.session_state.get("scenarios", {}).get(wh_key, {})


def scn_checked(saved):
    return [n for n, v in saved.items() if st.session_state.get(f"scn_ck_{v['id']}")]


def policy_badge(d, name):
    """정책 이름 + 배지: [Gurobi] / [예제] / [규칙]."""
    q = d.policies[name]
    b = BADGE["gurobi"] if q.requires_gurobi else (":orange-badge[예제]" if q.label.startswith("[예제]") else BADGE["rule"])
    return f"{_short_policy(q.label)} {b}"


def scenario_brief(rec):
    """목록의 주요 설정 요약: AMR 수 · Pod 선택 · 로봇 배정 (+ 배지)."""
    np_ = getattr(wt, "name_parts", None) or {}
    out = [f.format(rec["params"][k]) for k, f in (np_.get("params") or {}).items() if k in rec["params"]]
    for dk in np_.get("decisions") or []:
        d = wt.decisions.get(dk)
        if d and rec["policies"].get(dk) in d.policies:
            out.append(policy_badge(d, rec["policies"][dk]))
    return " · ".join(out)


def rec_kpis(rec):
    """화면에 쓸 KPI: 반복 실행이면 시드 평균, 아니면 그 실행 값."""
    rows = seed_kpis(rec)
    return mean_kpis(rows, list(rows[0])) if rows else rec["kpi"]


def scn_select_all():
    on = st.session_state.get("scn_all", False)
    for v in scn_saved().values():
        st.session_state[f"scn_ck_{v['id']}"] = on


def scn_show_cb():
    names = scn_checked(scn_saved())
    if len(names) > MAX_COMPARE:
        st.session_state["scn_msg"] = f"비교는 {MAX_COMPARE}개까지 할 수 있습니다 (지금 {len(names)}개 선택)."
        return
    st.session_state["scn_show"] = names
    st.session_state["scn_msg"] = None


def scn_delete_cb():
    """삭제: 체크한 시나리오를 지우고 '되돌리기'용으로 잠시 보관 (확인 대화 없이 지우되 되돌릴 수 있음)."""
    saved = scn_saved()
    names = scn_checked(saved)
    if not names:
        st.session_state["scn_msg"] = "삭제할 시나리오를 체크해 주세요."
        return
    order = list(saved)
    st.session_state["scn_trash"] = [(n, order.index(n), saved[n]) for n in names]
    for n in names:
        st.session_state.pop(f"scn_ck_{saved[n]['id']}", None)
        saved.pop(n, None)
    st.session_state["scn_show"] = [n for n in st.session_state.get("scn_show", []) if n not in names]
    st.session_state["scn_toast"] = f"{len(names)}개 시나리오를 삭제했습니다. 바로 아래 [되돌리기]로 되살릴 수 있습니다."


def scn_undo_cb():
    saved = st.session_state.setdefault("scenarios", {}).setdefault(wh_key, {})
    items = list(saved.items())
    for n, pos, rec in sorted(st.session_state.pop("scn_trash", []), key=lambda x: x[1]):
        items.insert(min(pos, len(items)), (n, rec))
    saved.clear()
    saved.update(items)
    st.session_state["scn_toast"] = "삭제를 되돌렸습니다."


def scn_export():
    """모두 내보내기: 다시 실행하는 데 필요한 설정 + 반복 KPI (시뮬레이션 기록은 같은 시드로 다시 실행해 복원)."""
    out = []
    for n, v in scn_saved().items():
        out.append({"name": n, "kind": v["kind"], "params": v["params"], "policies": v["policies"], "time": v["time"],
                    **{k: v[k] for k in ("base", "multi", "reps") if v.get(k) is not None}})
    return json.dumps({"warehouse": wh_key, "scenarios": out}, ensure_ascii=False, indent=1, default=float)


def scn_import(data):
    """불러오기: 저장된 설정(같은 시드)으로 다시 실행해 결과를 복원. 같은 이름이 있으면 덮어씀."""
    n_ok = 0
    for s_ in data.get("scenarios", []):
        p, pol, kind = s_["params"], s_["policies"], s_.get("kind", "sim")
        extra = {k: s_[k] for k in ("multi", "reps") if s_.get(k) is not None}
        if s_.get("base"):
            extra["base"] = tuple(s_["base"])
        run_sim(p, pol, slot="opt_sim" if kind == "opt" else "sim", name=s_["name"], kind=kind, view=False, **extra)
        n_ok += 1
    return n_ok


def load_condition(rec, p_change=None, pol_change=None):
    """[이 조건으로 실행]: 그 시나리오의 설정 + 제안한 변경을 실행 탭 입력칸에 넣고 그 탭으로 이동.
    최적화 시나리오면 시뮬레이션(Gurobi) 페이지(Gurobi로 고른 의사결정 그대로), 아니면 시뮬레이션(Heuristic) 페이지."""
    p = dict(rec["params"], **(p_change or {}))
    opt = rec["kind"] == "opt"
    pol = dict(rec["base"][1] if opt and rec.get("base") else rec["policies"])
    pol.update({dk: v for dk, v in (pol_change or {}).items()})
    for q in wt.params:
        if q.key in p:
            st.session_state[f"{wh_key}:{q.key}"] = p[q.key]
    for dk, d in wt.decisions.items():
        if pol.get(dk) in d.policies and not d.policies[pol[dk]].requires_gurobi:
            st.session_state[f"{wh_key}:pol:{dk}"] = pol[dk]
        if opt and any(q.requires_gurobi for q in d.policies.values()):
            st.session_state[f"{wh_key}:opt:{dk}"] = rec["policies"][dk] if d.policies[rec["policies"][dk]].requires_gurobi else "__rule__"
    labels = {q.key: q.short_label for q in wt.params}
    what = ", ".join([f"{labels.get(k, k)} → {v}" for k, v in (p_change or {}).items()]
                     + [f"{wt.decisions[dk].label} → {wt.decisions[dk].policies[v].label}" for dk, v in (pol_change or {}).items()])
    tab = "opt" if opt else "sim"
    st.session_state[f"{tab}_load_msg"] = (f"📊 시나리오 비교의 제안대로 '{rec_name(rec)}' 설정에 **{what or '변경 없음'}**을(를) 넣었습니다. "
                                           "③ 실행에서 실행하세요.")
    go_page("opt" if opt else "sim")


def rec_name(rec):
    return next((n for n, v in scn_saved().items() if v is rec), "")


def fix_in_settings(group):
    """[창고 설정에서 고치기]: 창고 설정 페이지의 해당 하위 탭으로 이동."""
    go_page("wh")
    mains_ = [g for g in wt.main_groups if any(p.group == g for p in wt.params)]
    if group in mains_:
        st.session_state["wh_subtab"] = f"{CIRCLED[mains_.index(group)]} {group}"


def warning_banners(res, kp):
    """모델 경고: 주황 배너 + 발생 횟수 + '결과 해석에 주의' + (고칠 곳이 있으면) [창고 설정에서 고치기]."""
    counts = res.get("warning_counts") or {}
    for i, w in enumerate(res["warnings"]):
        fix = next((f for f in getattr(api, "WARN_FIX", []) if f[0] in w), None)
        n = counts.get(w)
        with st.container(key=f"warnbox_{kp}_{i}"):
            st.markdown(f"**⚠ {w}**" + (f" — **{n:,}회** 발생" if n else "") + "  \n결과 해석에 주의하세요."
                        + (f" {fix[1]}" if fix else ""))
            if fix and fix[2]:
                st.button("창고 설정에서 고치기 →", key=f"fix_{kp}_{i}", on_click=fix_in_settings, args=(fix[2],))


def ai_box(note, key, on_redo, recs=None):
    """AI 해설 상자: 상단 배지 [AI 생성 · 모델 · 걸린 시간 · 참고용] → 요약 → 근거(LLM, 숫자 검증 표시)
    → 다음에 해 볼 것(코드가 정한 문장 그대로, [이 조건으로 실행]) → 다시 쓰기.
    recs: {'a': 기준 rec, 'b': 비교 rec} 또는 {None: rec} ([이 조건으로 실행]이 설정을 가져올 시나리오)."""
    checks = note.get("checks") or {}

    def flag(bad):
        return f" :orange-badge[⚠ 확인 필요: {', '.join(bad)}]" if bad else ""
    with st.container(border=True, key=key):
        st.markdown(f":violet-badge[AI 생성 · {note['model']} · {note['secs']:.0f}초 · 참고용]",
                    help="요약·근거는 로컬 LLM이 KPI와 코드 판정을 읽고 쓴 문장입니다. 넘겨준 값에 없는 숫자가 나오면 "
                         "'⚠ 확인 필요'를 붙입니다(새로 계산했거나 지어낸 숫자일 수 있음). '다음에 해 볼 것'은 코드가 판정 결과로 정한 후보입니다.")
        st.markdown(note["summary"] + flag(checks.get("summary")))
        if note["points"]:
            pc = checks.get("points") or [[]] * len(note["points"])
            st.markdown("**근거**\n" + "\n".join(f"- {x}{flag(b)}" for x, b in zip(note["points"], pc)))
        ideas = note.get("ideas") or []
        if ideas:
            st.markdown("**다음에 해 볼 것** :gray[(코드가 판정 결과로 정한 실험 후보)]")
            for i, it in enumerate(ideas):
                it = it if isinstance(it, dict) else {"text": it}
                c1, c2 = st.columns([5, 1.3], vertical_alignment="center")
                c1.markdown(f"- {it['text']}")
                target = (recs or {}).get(it.get("target"))
                if (it.get("params") or it.get("policies")) and target is not None:
                    c2.button("이 조건으로 실행", key=f"{key}_go{i}", on_click=load_condition,
                              args=(target, it.get("params"), it.get("policies")), width="stretch",
                              help="그 시나리오의 설정에 이 변경을 넣어 실행 페이지를 엽니다. 실행은 ③ 실행에서 직접 누릅니다.")
        st.button("다시 쓰기", key=f"{key}_redo", on_click=on_redo)


def ai_single(name, rec, saved, ph, auto=True):
    """시나리오 하나의 AI 해설 (자리 ph에 씀). auto=False면 저장된 해설이 없을 때 [AI 해설 쓰기] 버튼만."""
    note = rec.get("ai")
    if note is not None and rec["kind"] == "opt" and not note.get("with_compare") \
            and (rec.get("multi") or rule_match(rec, saved)):
        note = None     # 규칙 기반 비교가 새로 생겼으면 비교까지 넣어 다시 씀
    with ph.container():
        st.markdown("#### 🤖 AI 해설")
        if note is None:
            if not auto and not st.session_state.get(f"ai_go_{rec['id']}"):
                st.button("AI 해설 쓰기", key=f"ai_btn_{rec['id']}",
                          on_click=lambda: st.session_state.__setitem__(f"ai_go_{rec['id']}", True))
                return
            models = assistant.list_models()
            if llm_offline_banner(models, "AI 해설을 쓰지 못했습니다"):
                banner("코드가 계산한 요약: " + summary.headline(rec["sim"]["res"], rec["sim"]["params"]), "info")
                return
            model = assistant.DEFAULT_MODEL if assistant.DEFAULT_MODEL in models else models[0]
            rows = None
            if rec["kind"] == "opt":
                if rec.get("multi"):
                    rows = multi_table(rec["multi"]).to_dict("records")
                elif rule_match(rec, saved):
                    rows = single_table(saved[rule_match(rec, saved)]["sim"], rec["sim"]).to_dict("records")
            with st.spinner(f"AI가 '{name}' 결과를 읽고 해설을 쓰는 중입니다… (로컬 LLM, 보통 10~50초)"):
                try:
                    note = agent.explain_result(wt, rec["sim"], rec["kind"], rows, multi=bool(rec.get("multi")), model=model)
                except RuntimeError as e:
                    banner(f"AI 해설을 쓰지 못했습니다: {e}", "warn")
                    return
            note["with_compare"] = rows is not None
            rec["ai"] = note
        ai_box(note, f"ai_{rec['id']}", lambda: rec.pop("ai", None), {None: rec})


def scenario_settings(rec):
    """이 시나리오를 실행할 때 쓴 설정: 그룹별 입력값 + 의사결정 정책 (헤더 아래 접기)."""
    p, pol = rec["params"], rec["policies"]
    opt = rec["kind"] == "opt"
    rows_by_group = {}
    for q in wt.params:
        if q.key not in p or q.used_by:                       # 정책 전용 값은 정책 표에서 함께
            continue
        if q.group == wt.solver_group and not opt:            # 솔버 설정은 최적화 시나리오만
            continue
        rows_by_group.setdefault(q.group, []).append({"항목": q.label, "값": _val(q, p[q.key])})
    prow = []
    for dk, d in wt.decisions.items():
        if pol.get(dk) not in d.policies:
            continue
        pq = d.policies[pol[dk]]
        prow.append({"의사결정": d.label, "정책": pq.label + (" (Gurobi)" if pq.requires_gurobi else "")})
        for q in wt.params:                                    # 고른 정책에서만 쓰는 값
            if q.used_by == (dk, pol[dk]) and q.key in p:
                prow.append({"의사결정": f"└ {q.label}", "정책": _val(q, p[q.key])})
    with st.expander("⚙️ 이 시나리오의 설정"):
        cols = st.columns(2)
        for i, g in enumerate(rows_by_group):
            with cols[i % 2]:
                st.markdown(f"**{g}**")
                st.dataframe(pd.DataFrame(rows_by_group[g]), hide_index=True, width="stretch", key=f"set_{rec['id']}_{i}")
        st.markdown("**의사결정 정책**")
        st.dataframe(pd.DataFrame(prow), hide_index=True, width="stretch", key=f"set_{rec['id']}_pol")


def _val(q, v):
    """파라미터 값을 화면 글자로 (선택지는 이름, 비율 표시는 배율, 실수는 짧게)."""
    if q.options:
        return str(q.options.get(v, v))
    if q.scale and q.scale != 1 and isinstance(v, (int, float)):
        return f"{v * q.scale:g}"
    return fmt(v, 2) if isinstance(v, float) else (fmt(v) if isinstance(v, (int, np.integer)) else str(v))


def scenario_downloads(name, rec, kp):
    """⑦ 다운로드: [CSV] [JSON]을 한 곳에."""
    sim = rec["sim"]
    k = dict(sim["res"]["kpi"], **summary.extras(sim["res"], sim["params"]))
    payload = {"warehouse": wh_key, "name": name, "kind": rec["kind"], "params": sim["params"], "policies": sim["policies"],
               "kpi": k, "warnings": sim["res"]["warnings"], "warning_counts": sim["res"].get("warning_counts", {}),
               **({"seed_kpis": seed_kpis(rec)} if seed_kpis(rec) else {})}
    row = pd.DataFrame([{"시나리오": name, **k, **{f"설정:{a}": b for a, b in sim["params"].items()},
                         **{f"정책:{a}": b for a, b in sim["policies"].items()}}])
    with st.container(horizontal=True):
        st.markdown("**⑦ 내려받기**")
        st.download_button("CSV", row.to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv", key=f"{kp}_csv")
        st.download_button("JSON", json.dumps(payload, ensure_ascii=False, indent=2, default=float), f"{name}.json",
                           "application/json", key=f"{kp}_json")


def scenario_single(name, rec, saved, kp, ai_auto=True):
    """시나리오 하나: ① 헤더(+설정 접기) ② 경고 ③ KPI 카드 ④ AI 해설(맨 마지막에 씀) ⑤ 운영 상태 ⑥ 상세 ⑦ 내려받기."""
    sim = rec["sim"]
    res, sp = sim["res"], sim["params"]
    reps = seed_kpis(rec)
    st.markdown(f"### {name} {KIND_LABEL.get(rec['kind'], '')}")
    st.caption(f"실행 시간 {res['wall_time_s']:.2f}초 · KPI 집계 구간: 워밍업 {sp['warmup_minutes']}분 이후 ~ {sp['sim_minutes']}분 · "
               f"저장 {rec['time']}"
               + (f" · 시드 {len(reps)}개 반복 실행 (카드·그림은 첫 시드 seed={sp.get('seed')}, 비교표는 평균)" if reps else ""))
    scenario_settings(rec)
    warning_banners(res, kp)                                        # ②
    result_kpis(res, sp, kp)                                        # ③
    verdict_badges(res, sp)
    if rec["kind"] == "opt":
        opt_compare(name, rec, saved)
        result_solver(res, kp)
    ph = st.empty()                                                 # ④ AI 해설 자리 (표·차트를 다 그린 뒤 씀)
    AI_JOBS.append(lambda: ai_single(name, rec, saved, ph, auto=ai_auto))
    st.markdown("#### 운영 상태")                                     # ⑤
    result_charts(res, sp, kp)
    result_detail(sim, kp)                                          # ⑥
    scenario_downloads(name, rec, kp)                               # ⑦


# ----------------------------------------------------------------------------- N개 비교
def compare_settings(order, saved):
    """① 무엇이 다른가: 값이 다른 설정·정책만, 정책은 [규칙]/[Gurobi]/[예제] 배지. 기준과 다른 항목 수도 셈."""
    base = saved[order[0]]
    rows, ndiff = [], {n: 0 for n in order[1:]}
    for q in wt.params:
        vals = [saved[n]["params"].get(q.key) for n in order]
        if any(v is None for v in vals) or len({json.dumps(v, default=str) for v in vals}) == 1:
            continue
        rows.append([q.label] + [_val(q, v) for v in vals])
        for n in order[1:]:
            ndiff[n] += saved[n]["params"].get(q.key) != base["params"].get(q.key)
    for dk, d in wt.decisions.items():
        vals = [saved[n]["policies"].get(dk) for n in order]
        if any(v not in d.policies for v in vals) or len(set(vals)) == 1:
            continue
        rows.append([d.label] + [policy_badge(d, v) for v in vals])
        for n in order[1:]:
            ndiff[n] += saved[n]["policies"].get(dk) != base["policies"].get(dk)
    return rows, ndiff


def md_table(header, rows):
    esc = lambda x: str(x).replace("|", "\\|")   # noqa: E731
    return "\n".join(["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


VERDICT_STYLE = {"좋아짐": ("▲", "#15803d", "#dcfce7"), "나빠짐": ("▼", "#b91c1c", "#fee2e2"),
                 "같음": ("＝", "#6b7280", "#f3f4f6"), "차이 불확실": ("≈", "#b45309", "#fef3c7"),
                 "—": ("○", "#6b7280", "transparent")}


def kpi_verdict(name, base, other, ci_a=None, ci_b=None):
    """판정: 성과 KPI 방향으로 좋아짐/나빠짐, ±1% 이내 같음, 반복 실행의 95% 신뢰구간이 겹치면 '차이 불확실', 방향 없음 '—'."""
    v = summary.judge(name, base, other)
    if v in ("좋아짐", "나빠짐") and (ci_a or ci_b):
        ha, hb = (ci_a or (base, 0.0))[1], (ci_b or (other, 0.0))[1]
        if abs(other - base) <= ha + hb:
            return "차이 불확실"
    return v


def compare_table(order, saved):
    """③ KPI 비교표 (묶음: 처리 성과 / 속도 / 자원 사용 / 효율). 열 = 시나리오, 기준 대비 차이·판정(▲▼, 색).
    반복 실행 시나리오는 평균 ± 95% 신뢰구간. 돌려주는 값: (HTML, 판정 묶음 {이름: [판정...]}, 차이% 묶음)."""
    ks = {n: rec_kpis(saved[n]) for n in order}
    cis = {n: {k: summary.ci95([r.get(k) for r in seed_kpis(saved[n])]) for k in summary.PERF_KPIS} if seed_kpis(saved[n]) else {}
           for n in order}
    base = order[0]
    verdicts, pcts = {n: [] for n in order[1:]}, {n: [] for n in order[1:]}
    head = "<tr><th>KPI</th>" + "".join(f"<th>{html.escape(n)}{' (기준)' if i == 0 else ''}</th>" for i, n in enumerate(order)) + "</tr>"
    body = []
    for gname, keys in summary.KPI_GROUPS:
        body.append(f'<tr class="grp"><td colspan="{len(order) + 1}">{gname}</td></tr>')
        for k in keys:
            d = summary.direction(k)
            tip = html.escape(summary.kpi_help(k))
            cells = [f'<td class="kn" title="{tip}">{html.escape(summary.display_name(k))} <span class="dir">{summary.DIR_ICON[d]}</span> <span class="info">ⓘ</span></td>']
            a = ks[base].get(k)
            for i, n in enumerate(order):
                v, ci = ks[n].get(k), cis[n].get(k)
                val = summary.fmt_kpi(k, v) + (f" <span class='ci'>± {ci[1]:.{summary.kpi_digits(k)}f}</span>" if ci else "")
                if i == 0:
                    cells.append(f"<td class='v'>{val}</td>")
                    continue
                verdict = kpi_verdict(k, a, v, cis[base].get(k), ci) if _ok(a) and _ok(v) else "—"
                pct = (v - a) / abs(a) * 100 if _ok(a) and _ok(v) and a else None
                verdicts[n].append(verdict)
                pcts[n].append(pct)
                icon, fg, bg = VERDICT_STYLE.get(verdict, VERDICT_STYLE["—"])
                dtxt = "" if pct is None else f"{pct:+.1f}%"
                why = "같은 처리량에서 가동률이 낮으면 같은 일을 더 적은 작업으로 했다는 뜻" if d is None else verdict
                cells.append(f"<td class='v'>{val}<div class='dv' style='color:{fg};background:{bg}' title='{why}'>"
                             f"{icon} {dtxt} {verdict if verdict != '—' else '방향 없음'}</div></td>")
            body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="cmp">{head}{"".join(body)}</table>', verdicts, pcts


def solver_cost_card(order, saved):
    """⑤ 솔버 비용: 결정당 평균 계산 시간(시간 제한 대비) · 결정 횟수 · 총 계산 시간. 성과 KPI와 따로, % 변화는 표시 안 함."""
    rows, facts = [], {}
    for n in order:
        rec = saved[n]
        k, p = rec["kpi"], rec["params"]
        ms, nd = k.get(summary.SOLVER_KPI), k.get("의사결정 횟수")
        uses_gurobi = any(wt.decisions[dk].policies[v].requires_gurobi for dk, v in rec["policies"].items()
                          if dk in wt.decisions and v in wt.decisions[dk].policies)
        lim = p.get("solver_time_limit")
        lim_txt = (f"시간 제한 {lim * 1000:,.0f} ms {'이내' if ms is not None and ms <= lim * 1000 else '초과'}"
                   if uses_gurobi and lim else "휴리스틱 (시간 제한 없음)")
        tot = (ms or 0) * (nd or 0) / 1000.0
        rows.append(f"**{n}** — 평균 {summary.fmt_kpi(summary.SOLVER_KPI, ms)} ms / 결정 ({lim_txt}) · 결정 {nd or 0:,}회 · 총 {tot:.2f}초")
        facts[n] = {"결정당 평균 계산시간(ms)": round(float(ms or 0), 2), "결정 횟수": int(nd or 0), "총 계산시간(초)": round(tot, 2),
                    "시간 제한(ms)": (lim * 1000 if uses_gurobi and lim else None)}
    with st.container(border=True, key="cmp_solver"):
        st.markdown('<div class="stage-h">⑤ 솔버 비용</div>', unsafe_allow_html=True)
        st.markdown("\n".join(f"- {r}" for r in rows),
                    help=summary.KPI_INFO[summary.SOLVER_KPI][0] + ". 그래서 성과 KPI 판정·차이 차트에는 넣지 않습니다.")
    return facts


def pair_ai_job(na, nb, saved, ph, verdict_rows, diff_rows, solver_facts):
    """기준 vs 비교 시나리오 하나의 AI 해설 (조합별 캐시)."""
    ra, rb = saved[na], saved[nb]
    cache = st.session_state.setdefault("pair_ai", {})
    key = f"{ra['id']}_{rb['id']}"
    with ph.container():
        st.markdown(f"#### 🤖 AI 해설 — '{nb}' vs 기준 '{na}'")
        note = cache.get(key)
        if note is None:
            models = assistant.list_models()
            if llm_offline_banner(models, "AI 해설을 쓰지 못했습니다"):
                v = [r["판정"] for r in verdict_rows]
                banner(f"코드 판정 요약: '{nb}'가 '{na}'보다 "
                       f"좋아진 성과 KPI {v.count('좋아짐')}개, 나빠진 성과 KPI {v.count('나빠짐')}개.", "info")
                return
            model = assistant.DEFAULT_MODEL if assistant.DEFAULT_MODEL in models else models[0]
            ka, kb = rec_kpis(ra), rec_kpis(rb)
            thr_same = next((r["판정"] for r in verdict_rows if r["KPI"] == summary.THROUGHPUT), "") == "같음"
            ratios = [ka.get(summary.RATIO), kb.get(summary.RATIO)]
            demand_limited = thr_same and all(_ok(x) and x >= 99.0 for x in ratios)
            ex_fix = {dk: d.default for dk, d in wt.decisions.items()
                      if ra["policies"].get(dk) in d.policies and d.policies[ra["policies"][dk]].label.startswith("[예제]")}
            opu = rb["params"].get("orders_per_hour")
            load_up = {"orders_per_hour": int(round(opu * 1.5 / 50) * 50)} if opu else None
            with st.spinner(f"AI가 '{na}'와 '{nb}'를 비교해 해설을 쓰는 중입니다… (로컬 LLM, 보통 10~50초)"):
                try:
                    note = agent.explain_pair(na, nb, ra["kind"], rb["kind"], diff_rows, verdict_rows, _judge(ra), _judge(rb),
                                              model=model, solver_cost={na: solver_facts.get(na), nb: solver_facts.get(nb)},
                                              demand_limited=demand_limited, example_fix=ex_fix, load_up=load_up)
                except RuntimeError as e:
                    banner(f"AI 해설을 쓰지 못했습니다: {e}", "warn")
                    return
            cache[key] = note
        ai_box(note, f"pair_ai_{key}", lambda: cache.pop(key, None), {"a": ra, "b": rb})


def _judge(rec):
    """시나리오 하나의 코드 판정 (AI 해설에 넘김)."""
    res, p = rec["sim"]["res"], rec["params"]
    sd = summary.saturation_detail(res, p)
    nom = summary.nominal_ratio(res["kpi"], p)
    return {"도착 대비 처리율(%)": None if sd["ratio"] is None else round(sd["ratio"], 1),
            "설정 주문량 대비 처리량(%)": None if nom is None else round(nom, 1), "포화 판정": sd["label"],
            "판정 이유": sd["reason"], "병목": summary.bottleneck(res["kpi"]),
            "AMR 평균 가동률(%)": round(float(res["kpi"].get(summary.AMR_UTIL) or 0), 1),
            "스테이션 평균 가동률(%)": round(float(res["kpi"].get(summary.STATION_UTIL) or 0), 1)}


def compare_view(names, saved):
    """2~5개 비교: 기준 선택 → ① 무엇이 다른가 → ② 판정 요약 → ③ KPI 비교표 → ④ 비교 차트 → ⑤ 솔버 비용
    → ⑥ AI 해설(기준 vs 각 시나리오, 맨 마지막에 씀) → ⑦ 시나리오별 상세 탭."""
    if st.session_state.get("cmp_base") not in names:
        st.session_state["cmp_base"] = names[0]          # 기본: 먼저 저장한 시나리오
    base = st.selectbox("기준 시나리오", names, key="cmp_base",
                        help="차이·판정은 모두 이 시나리오 대비입니다. 기본은 먼저 저장한 시나리오입니다.")
    order = [base] + [n for n in names if n != base]
    st.markdown(" · ".join(f"**{n}** {KIND_LABEL.get(saved[n]['kind'], '')}" for n in order))
    # ① 무엇이 다른가
    rows, ndiff = compare_settings(order, saved)
    with st.container(border=True, key="cmp_diff"):
        st.markdown('<div class="stage-h">① 무엇이 다른가 (설정)</div>', unsafe_allow_html=True)
        if rows:
            st.markdown(md_table(["항목"] + [f"{n}{' (기준)' if i == 0 else ''}" for i, n in enumerate(order)], rows))
        else:
            st.caption("고른 시나리오의 설정이 모두 같습니다 (차이는 난수 영향일 수 있음).")
        for n, c in ndiff.items():
            if c >= 2:
                banner(f"'{n}'는 기준과 설정이 {c}개 달라서 어떤 변경의 효과인지 구분이 어렵습니다.", "info")
    # ③ KPI 표를 먼저 계산 (② 판정 요약에 씀)
    table, verdicts, pcts = compare_table(order, saved)
    # ② 판정 요약 (성과 KPI)
    with st.container(border=True, key="cmp_verdict"):
        st.markdown('<div class="stage-h">② 판정 요약 (성과 KPI, 기준 대비)</div>', unsafe_allow_html=True)
        for n in order[1:]:
            v = verdicts[n]
            st.markdown(f"**{n}** — :green-badge[좋아짐 {v.count('좋아짐')}] :gray-badge[같음 {v.count('같음')}] "
                        f":red-badge[나빠짐 {v.count('나빠짐')}] :orange-badge[차이 불확실 {v.count('차이 불확실')}] "
                        f":gray[방향 없음 {v.count('—')}]")
    # ③ KPI 비교표
    with st.container(border=True, key="cmp_table"):
        st.markdown('<div class="stage-h">③ KPI 비교표</div>', unsafe_allow_html=True)
        st.markdown(table, unsafe_allow_html=True)
        if not any(seed_kpis(saved[n]) for n in order):
            banner("한 번씩 실행한 결과라 난수 영향이 있습니다. 차이가 작으면 반복 횟수 (시드 수)를 2 이상으로 실행해 "
                   "평균 ± 95% 신뢰구간으로 확인해 보세요.", "info")
        else:
            st.caption("± = 시드 반복 실행의 95% 신뢰구간. 구간이 겹치면 '차이 불확실'입니다.")
    # ④ 비교 차트
    with st.container(border=True, key="cmp_charts"):
        st.markdown('<div class="stage-h">④ 비교 차트</div>', unsafe_allow_html=True)
        perf_dir = [k for k in summary.PERF_KPIS if summary.direction(k)]
        idx = [summary.PERF_KPIS.index(k) for k in perf_dir]
        st.plotly_chart(viz.compare_diff_figure([summary.display_name(k) for k in perf_dir],
                                                [(n, [pcts[n][i] for i in idx]) for n in order[1:]],
                                                [[verdicts[n][i] for i in idx] for n in order[1:]]),
                        width="stretch", key="cmp_diff_fig")
        g1, g2 = st.columns(2)
        with g1:
            col = summary.BACKLOG_COL
            series = [saved[n]["sim"]["res"]["samples"] for n in order]
            same = all([s_.get(col) for s_ in series[0]] == [s_.get(col) for s_ in s] for s in series[1:])
            if same:
                st.caption(":gray-badge[동일] 고른 시나리오 모두 같습니다 (같은 주문 도착 · 수요 제한 상태라 대기 주문이 정책과 무관).")
            st.plotly_chart(viz.compare_line_figure([(n, saved[n]["sim"]["res"]["samples"]) for n in order],
                                                    warmup_min=max(float(saved[n]["params"]["warmup_minutes"]) for n in order)),
                            width="stretch", key="cmp_backlog")
        with g2:
            st.plotly_chart(viz.compare_ecdf_figure([(n, saved[n]["sim"]["res"].get("cycle_times_min", [])) for n in order]),
                            width="stretch", key="cmp_ecdf")
        b = st.columns(3)
        for col_, (k, unit) in zip(b, [(summary.THROUGHPUT, "주문/시간"), (summary.CYCLE, "분"),
                                       ("AMR 1대당 주행거리 (m/시간)", "m/시간·대")]):
            vals = [rec_kpis(saved[n]).get(k) for n in order]
            errs = [(summary.ci95([r.get(k) for r in seed_kpis(saved[n])]) or (0, 0))[1] if seed_kpis(saved[n]) else 0
                    for n in order]
            col_.plotly_chart(viz.compare_bar_figure(order, [float(v) if _ok(v) else float("nan") for v in vals], k, unit,
                                                     errors=errs if any(errs) else None, digits=summary.kpi_digits(k)),
                              width="stretch", key=f"cmp_bar_{k}")
        st.caption("색: 기준 = 회색, 나머지 = 포인트 색 (모든 비교 차트 공통). 차이 차트는 성과 KPI만 (솔버 비용 제외).")
    # ⑤ 솔버 비용
    solver_facts = solver_cost_card(order, saved)
    # ⑥ AI 해설 (기준 vs 각 시나리오) — 자리만 잡고 맨 마지막에 씀
    base_rec = saved[base]
    for n in order[1:]:
        verdict_rows = []
        ka, kb = rec_kpis(base_rec), rec_kpis(saved[n])
        for i, k in enumerate(summary.PERF_KPIS):
            verdict_rows.append({"KPI": k, "A": summary.fmt_kpi(k, ka.get(k)), "B": summary.fmt_kpi(k, kb.get(k)),
                                 "차이 (%)": "—" if pcts[n][i] is None else f"{pcts[n][i]:+.1f}", "판정": verdicts[n][i]})
        drows = []
        for q in wt.params:
            va, vb = base_rec["params"].get(q.key), saved[n]["params"].get(q.key)
            if va != vb and va is not None and vb is not None:
                drows.append({"항목": q.label, "A": _val(q, va), "B": _val(q, vb)})
        for dk, d in wt.decisions.items():
            va, vb = base_rec["policies"].get(dk), saved[n]["policies"].get(dk)
            if va != vb and va in d.policies and vb in d.policies:
                drows.append({"항목": d.label + " (정책)", "A": d.policies[va].label, "B": d.policies[vb].label})
        ph = st.empty()
        AI_JOBS.append(lambda n=n, ph=ph, vr=verdict_rows, dr=drows: pair_ai_job(base, n, saved, ph, vr, dr, solver_facts))
    # ⑦ 시나리오별 상세
    st.markdown("#### ⑦ 시나리오별 상세")
    for n, t in zip(order, st.tabs([f"{n}" for n in order])):
        with t:
            scenario_single(n, saved[n], saved, f"scn_{saved[n]['id']}", ai_auto=False)


def model_assumptions():
    """⑧ 시뮬레이터 공통 가정: 흐름(단계 칩 + 화살표, 의사결정은 보라 배지) + 카테고리별 단순화 가정."""
    sim_mod = getattr(api, "sim", None)
    flow, groups = getattr(sim_mod, "MODEL_FLOW", None), getattr(sim_mod, "MODEL_ASSUMPTIONS", None)
    with st.expander("📘 시뮬레이터 공통 가정 (모든 시나리오에 같은 모델 단순화)"):
        banner("결과는 절대값보다 **시나리오 간 상대 비교**로 해석하세요.", "info")
        if not (flow and groups):
            st.markdown(sim_mod.__doc__ if sim_mod else "")
            return
        chips = '<span class="flow-arrow">→</span>'.join(
            f'<span class="flow-chip{" dec" if dec else ""}">{html.escape(t)}</span>' for t, dec in flow)
        st.markdown(f'<div class="flow">{chips}</div>', unsafe_allow_html=True)
        st.caption(f"보라색 = 콘솔에서 고르는 의사결정 정책 · {getattr(sim_mod, 'MODEL_FLOW_NOTE', '')}")
        cols = st.columns(2)
        for i, (cat, items) in enumerate(groups.items()):
            with cols[i % 2]:
                st.markdown(f"**{cat}**\n" + "\n".join(f"- {x}" for x in items))


if PAGE == "cmp":
    page_header()
    saved = scn_saved()
    st.markdown("#### 저장된 시나리오")
    t_msg = st.session_state.pop("scn_toast", None)
    if t_msg:
        st.toast(t_msg, icon="🗑️" if "삭제했" in t_msg else "↩️")
    banner("시나리오는 이 브라우저 세션에만 저장됩니다. **새로고침하면 사라집니다.** 필요하면 내보내 두세요.", "info")
    with st.container(horizontal=True, key="scn_io_btns"):
        st.download_button("모두 내보내기 (JSON)", scn_export(), "scenarios.json", "application/json", key="scn_export",
                           disabled=not saved, help="설정·반복 KPI를 저장합니다. 불러오면 같은 시드로 다시 실행해 결과를 복원합니다.")
        with st.popover("불러오기"):
            up = st.file_uploader("시나리오 JSON", type="json", key=f"scn_up_{st.session_state.get('scn_up_n', 0)}")
            if up is not None and st.button("불러와서 다시 실행", key="scn_import", type="primary"):
                try:
                    n_ok = scn_import(json.loads(up.getvalue().decode("utf-8")))
                    st.session_state["scn_up_n"] = st.session_state.get("scn_up_n", 0) + 1
                    st.session_state["scn_toast"] = f"시나리오 {n_ok}개를 불러와 다시 실행했습니다."
                    st.rerun()
                except (ValueError, KeyError) as e:
                    st.error(f"불러오지 못했습니다: {e}")
    if st.session_state.get("scn_trash"):
        with st.container(horizontal=True, vertical_alignment="center", key="scn_undo_row"):
            st.markdown(f":gray[🗑️ 방금 {len(st.session_state['scn_trash'])}개를 삭제했습니다: "
                        + ", ".join(n for n, *_ in st.session_state["scn_trash"]) + "]")
            st.button("되돌리기", key="scn_undo", on_click=scn_undo_cb)
    if not saved:
        st.info("시뮬레이션(Heuristic) 페이지 또는 시뮬레이션(Gurobi) 페이지의 **③ 실행**에서 실행하면 결과가 여기에 시나리오로 쌓입니다.")
    else:
        widths = [0.45, 3.2, 3.6, 1.2, 1.2, 0.5, 1.0]
        with st.container(border=True, key="scn_list"):
            h = st.columns(widths, vertical_alignment="center")
            h[0].checkbox("전체 선택", key="scn_all", label_visibility="collapsed", on_change=scn_select_all,
                          help="전체 선택 / 해제")
            for c, t in zip(h[1:], ["**시나리오 이름 · 유형**", "**주요 설정**", "**처리량** (주문/h)", "**평균 사이클** (분)", "**⚠**", "**저장 시각**"]):
                c.markdown(t)
            for n, v in saved.items():
                c = st.columns(widths, vertical_alignment="center")
                c[0].checkbox(n, key=f"scn_ck_{v['id']}", label_visibility="collapsed")
                c[1].markdown(f"{n}  \n{KIND_LABEL.get(v['kind'], '')}" + (f" :gray-badge[시드 {len(seed_kpis(v))}개]" if seed_kpis(v) else ""))
                c[2].markdown(scenario_brief(v))
                k = rec_kpis(v)
                c[3].markdown(summary.fmt_kpi(summary.THROUGHPUT, k.get(summary.THROUGHPUT)))
                c[4].markdown(summary.fmt_kpi(summary.CYCLE, k.get(summary.CYCLE)))
                ws = v["sim"]["res"]["warnings"]
                c[5].markdown("⚠" if ws else "", help=" / ".join(ws) if ws else None)
                c[6].markdown(v["time"])
        n_ck = len(scn_checked(saved))
        with st.container(horizontal=True, vertical_alignment="center", key="scn_btns"):
            st.button("결과 보기" if n_ck <= 1 else f"비교하기 ({n_ck}개)", type="primary", key="scn_show_btn",
                      on_click=scn_show_cb, disabled=n_ck == 0)
            st.markdown(f":gray[{n_ck}개 선택됨]" + (f" :orange[· 비교는 {MAX_COMPARE}개까지]" if n_ck > MAX_COMPARE else ""))
            st.space("stretch")
            st.button("삭제", key="scn_del_btn", on_click=scn_delete_cb, disabled=n_ck == 0, type="tertiary",
                      help="체크한 시나리오를 지웁니다. 지운 뒤 [되돌리기]로 되살릴 수 있습니다.")
    msg = st.session_state.pop("scn_msg", None)
    if msg:
        banner(msg, "info")

    show = [n for n in st.session_state.get("scn_show", []) if n in saved]
    if show:
        st.divider()
        if len(show) > 1:
            compare_view(show, saved)
        else:
            scenario_single(show[0], saved[show[0]], saved, f"scn_{saved[show[0]]['id']}", ai_auto=True)
        model_assumptions()                                         # ⑧
    for job in AI_JOBS:     # AI 해설은 표·차트를 다 그린 뒤 (로컬 LLM이 느려서 화면이 먼저 뜨게)
        job()
