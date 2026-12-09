"""결과 요약·판정: 처리율, 포화 판정, 병목, 한 줄 요약, 솔버 요약, 규칙 vs 최적화 판정.

창고 타입과 무관하게 KPI 이름(와 samples의 '대기 주문(backlog)')만 쓴다. 시뮬레이션 KPI 계산식은 바꾸지 않고,
여기서는 이미 나온 결과를 읽어 화면용 판단 지표만 계산한다.

병목 규칙(BUSY, bottleneck)은 wsim/agent.py의 BUSY·병목 규칙과 같게 유지한다.
나중에 agent.py가 이 모듈의 bottleneck()을 import하도록 통합할 예정이다.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

# ----------------------------------------------------------------------------- 판정 기준 (docs/USER_GUIDE.md '모델 가정과 한계'에 같은 값)
BUSY = 85.0               # 가동률(%)이 이 값 이상이면 병목 후보 (agent.py와 같음)
RATIO_STABLE = 95.0       # 처리율(%)이 이 값 이상이고 대기 주문 증가 추세가 없으면 '안정'
RATIO_SATURATED = 90.0    # 처리율(%)이 이 값 미만이면 '포화'
TREND_TAIL = 1 / 3        # 대기 주문 추세를 보는 구간: KPI 구간(워밍업 이후)의 마지막 1/3
MILD_SLOPE, MILD_RISE = 0.3, 5.0        # 증가 조짐: 기울기 ≥ 0.3건/분 이고 그 구간 상승폭 ≥ 5건 → '안정' 아님
STRONG_SLOPE, STRONG_RISE = 1.0, 20.0   # 계속 증가: 기울기 ≥ 1건/분 이고 상승폭 ≥ 20건 → '포화'
SAME_PCT = 1.0            # 규칙 vs 최적화: |차이| < 1% 면 '같음'

THROUGHPUT = "처리량 (주문/시간)"
CYCLE = "평균 주문 사이클 타임 (분)"
BACKLOG_END = "종료 시 대기 주문 수"
AMR_UTIL = "AMR 평균 가동률 (%)"
STATION_UTIL = "스테이션 평균 가동률 (%)"
BACKLOG_COL = "대기 주문(backlog)"
RATIO = "처리율 (%)"
SATURATION = "포화 판정"
BOTTLENECK = "병목"

# KPI 방향: high = 클수록 좋음, low = 작을수록 좋음, None = 방향 없음(가동률은 높다고 무조건 좋지 않음)
KPI_DIRECTION = {
    "처리량 (주문/시간)": "high", "처리량 (라인/시간)": "high", "Pod 방문당 피킹 라인 수": "high", RATIO: "high",
    "평균 주문 사이클 타임 (분)": "low", "P95 주문 사이클 타임 (분)": "low", "빈차 주행 비율 (%)": "low",
    "이동 중 길 비키기 대기 비율 (%)": "low", "교착 해소(예약 무시) 횟수": "low", "종료 시 대기 주문 수": "low",
    "종료 시 미완료 주문 수": "low", "AMR 1대당 주행거리 (m/시간)": "low", "의사결정 평균 계산시간 (ms)": "low",
    "AMR 평균 가동률 (%)": None, "스테이션 평균 가동률 (%)": None, "도착 주문 수": None, "의사결정 횟수": None,
}
# 특정 정책을 골랐을 때만 의미 있는 KPI: KPI 이름 → (의사결정, 정책)
CONDITIONAL_KPIS = {"이동 중 길 비키기 대기 비율 (%)": ("path_planning", "reservation"),
                    "교착 해소(예약 무시) 횟수": ("path_planning", "reservation")}


def direction(name: str):
    return KPI_DIRECTION.get(name)


# ----------------------------------------------------------------------------- KPI 정의 · 자릿수 · 묶음 (화면·AI 해설 공용)
P95 = "P95 주문 사이클 타임 (분)"
SOLVER_KPI = "의사결정 평균 계산시간 (ms)"   # 성과 KPI가 아니라 '솔버 비용' (시뮬레이션 시간에 반영되지 않는 실제 계산 시간)
NOMINAL_RATIO = "설정 주문량 대비 처리량 (%)"
# 이름 → (정의, 자릿수). 비율(%)은 소수 1자리, 시간(분·ms)은 소수 2자리로 통일
KPI_INFO = {
    THROUGHPUT: ("KPI 구간(워밍업 이후)에 완료한 주문 수를 시간당으로 환산한 값", 1),
    "처리량 (라인/시간)": ("KPI 구간에 피킹한 라인 수를 시간당으로 환산한 값", 1),
    RATIO: ("도착 대비 처리율 = 처리량 ÷ KPI 구간에 실제로 도착한 주문(시간당) × 100. "
            "워밍업 중에 도착해 KPI 구간에 끝난 주문도 분자에 들어가 100%를 조금 넘을 수 있습니다", 1),
    NOMINAL_RATIO: ("처리량 ÷ 설정한 시간당 주문량 × 100. 포아송 도착은 실제 도착량이 설정값에서 몇 % 흔들려 "
                    "주문을 다 처리해도 100%가 안 될 수 있습니다", 1),
    CYCLE: ("주문이 도착해서 마지막 라인 피킹이 끝날 때까지 걸린 시간의 평균 (KPI 구간에 끝난 주문)", 2),
    P95: ("주문 사이클 타임의 95번째 백분위수 (가장 느린 5% 주문의 경계)", 2),
    AMR_UTIL: ("AMR이 일(이동·들기·대기·피킹)을 한 시간 비율의 평균. 85%는 병목 경고선이지 목표가 아닙니다. "
               "같은 처리량에서 가동률이 낮으면 같은 일을 더 적은 작업으로 했다는 뜻입니다", 1),
    STATION_UTIL: ("스테이션에서 피킹한 시간 비율의 평균. 85%는 병목 경고선이지 목표가 아닙니다. "
                   "같은 처리량에서 가동률이 낮으면 같은 일을 더 적은 작업으로 했다는 뜻입니다", 1),
    "Pod 방문당 피킹 라인 수": ("pod를 한 번 가져올 때 집은 라인 수의 평균. 클수록 운반 한 번의 효율이 높습니다", 2),
    "AMR 1대당 주행거리 (m/시간)": ("AMR 한 대가 시간당 움직인 거리 (빈차 + 적재)", 0),
    "빈차 주행 비율 (%)": ("전체 주행거리 중 pod 없이 움직인 비율", 1),
    BACKLOG_END: ("시뮬레이션이 끝날 때 스테이션에 넘기지 못하고 기다리는 주문 수", 0),
    "종료 시 미완료 주문 수": ("시뮬레이션이 끝날 때 아직 끝나지 않은 주문 수 (대기 + 처리 중)", 0),
    "도착 주문 수": ("시뮬레이션 전체에서 도착한 주문 수", 0),
    "이동 중 길 비키기 대기 비율 (%)": ("예약 기반 경로에서 다른 AMR을 피해 기다린 시간 비율", 1),
    "교착 해소(예약 무시) 횟수": ("예약 기반 경로가 길을 못 찾아 예약을 무시하고 이동한 횟수", 0),
    SOLVER_KPI: ("결정 시점마다 정책(휴리스틱·Gurobi)이 계산한 실제 시간(벽시계)의 평균. 시뮬레이션 시계는 그동안 멈춰 있어 "
                 "AMR이 기다리지 않습니다 → 운영 지연이 아니라 솔버 비용", 2),
    "의사결정 횟수": ("운반 작업을 정한 결정 시점 수", 0),
}
# 비교표 묶음 (성과 KPI). 솔버 비용은 따로 카드로
KPI_GROUPS = [("처리 성과", [RATIO, THROUGHPUT]),
              ("속도", [CYCLE, P95]),
              ("자원 사용", [AMR_UTIL, STATION_UTIL]),
              ("효율", ["Pod 방문당 피킹 라인 수", "AMR 1대당 주행거리 (m/시간)", "빈차 주행 비율 (%)"])]
PERF_KPIS = [k for _, ks in KPI_GROUPS for k in ks]
DIR_TEXT = {"high": "높을수록 좋음", "low": "낮을수록 좋음", None: "방향 없음"}
DIR_ICON = {"high": "↑", "low": "↓", None: "○"}


DISPLAY_NAME = {RATIO: "도착 대비 처리율 (%)"}   # 저장 키는 그대로, 화면 이름만 (설정 주문량 대비 처리량과 구분)


def display_name(name: str) -> str:
    return DISPLAY_NAME.get(name, name)


def kpi_digits(name: str) -> int:
    return KPI_INFO.get(name, ("", 2))[1]


def fmt_kpi(name: str, v) -> str:
    """KPI 값을 자릿수 규칙대로 (비율 소수 1자리, 시간 소수 2자리, 개수 정수)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, (int, float, np.number)):
        return f"{float(v):,.{kpi_digits(name)}f}"
    return str(v)


def kpi_help(name: str) -> str:
    """ⓘ 툴팁: 정의 + 좋은 방향."""
    d = direction(name)
    return f"{KPI_INFO.get(name, ('', 2))[0]} · {DIR_TEXT[d]}"


def nominal_ratio(kpi: dict, params: dict) -> float | None:
    """설정 주문량 대비 처리량(%) = 처리량 ÷ 설정한 시간당 주문량 × 100 (도착 대비 처리율과 다른 값)."""
    nominal = float(params.get("orders_per_hour", 0) or 0)
    thr = kpi.get(THROUGHPUT)
    if not nominal or thr is None:
        return None
    return 100.0 * float(thr) / nominal


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci95(values) -> tuple[float, float] | None:
    """평균과 95% 신뢰구간 반폭 (t분포). 값이 2개 미만이면 None."""
    v = np.asarray([x for x in values if isinstance(x, (int, float, np.number)) and x == x], dtype=float)
    if v.size < 2:
        return None
    return float(v.mean()), _T95.get(v.size - 1, 1.96) * float(v.std(ddof=1)) / math.sqrt(v.size)


# ----------------------------------------------------------------------------- 처리율
def arrival_rate(res: dict | None, params: dict) -> float:
    """KPI 구간(워밍업 이후)에 실제로 도착한 주문 수(건/시간). 도착 기록이 없으면 설정한 시간당 주문량.

    포아송 도착은 시드마다 실제 도착량이 설정값에서 몇 % 흔들려서(기본 설정 400건/h → 371~422건/h),
    설정값으로 나누면 대기 주문이 0인 실행도 처리율 93%가 나온다. 그래서 실제 도착량을 분모로 쓴다.
    """
    nominal = float(params.get("orders_per_hour", 0) or 0)
    if not res or not res.get("arrivals"):
        return nominal
    w, T = float(params.get("warmup_minutes", 0)) * 60, float(params.get("sim_minutes", 0)) * 60
    if T <= w:
        return nominal
    n = sum(1 for a in res["arrivals"] if w < a <= T)
    return n / ((T - w) / 3600.0) if n else nominal


def _wave_window(res: dict | None, params: dict):
    """웨이브 도착이면 KPI 구간 안의 '완결된 웨이브 주기' [첫 경계, 마지막 경계)(초)와 주기 길이. 아니면 None.

    웨이브는 wave_minutes마다 묶음으로 도착해 대기 주문이 톱니 모양이 된다. 실행이 웨이브 도중에 끝나면
    막 도착한 묶음 때문에 처리율이 낮게, 대기 주문이 늘어나는 것처럼 보이므로(50분 실행에서 처리율 81%로
    '포화' 오판) 웨이브 주기 경계에 맞춰 판정한다.
    """
    if not res or params.get("arrival_mode") != "wave" or not params.get("wave_minutes"):
        return None
    wm = float(params["wave_minutes"]) * 60.0
    w, T = float(params.get("warmup_minutes", 0)) * 60, float(params.get("sim_minutes", 0)) * 60
    a = math.ceil(w / wm - 1e-9) * wm          # 워밍업 이후 첫 웨이브
    b = math.floor(T / wm + 1e-9) * wm         # 실행 안에서 끝까지 처리할 시간이 있었던 마지막 경계
    if b - a < wm:
        return None
    return a, b, wm


def throughput_ratio(kpi: dict, params: dict, res: dict | None = None) -> float | None:
    """처리율(%) = 처리량(주문/시간) ÷ 도착률 × 100. 도착률은 res가 있으면 KPI 구간의 실제 도착, 없으면 설정값.
    웨이브 도착이면 완결된 웨이브 주기 안에서 '완료 주문 수 ÷ 도착 주문 수'로 계산한다."""
    ww = _wave_window(res, params)
    if ww and res.get("completions") is not None:
        a, b, _ = ww
        n_arr = sum(1 for t in res["arrivals"] if a <= t < b)
        n_done = sum(1 for t in res["completions"] if a <= t < b)
        if n_arr:
            return 100.0 * n_done / n_arr
    rate = arrival_rate(res, params)
    thr = kpi.get(THROUGHPUT)
    if thr is None or not rate:
        return None
    return 100.0 * float(thr) / rate


# ----------------------------------------------------------------------------- 포화 판정
def backlog_trend(res: dict, params: dict) -> dict:
    """KPI 구간 마지막 1/3의 대기 주문 추세: 기울기(건/분), 그 구간 상승폭(기울기 × 길이), 시작·끝 값."""
    w = float(params.get("warmup_minutes", 0))
    pts = [(float(s["t_min"]), float(s[BACKLOG_COL])) for s in res.get("samples", []) if BACKLOG_COL in s and s["t_min"] >= w]
    ww = _wave_window(res, params)
    if ww:   # 웨이브: 각 웨이브가 도착하기 직전에 남아 있던 대기 주문(같은 위상)으로 추세를 봄
        a, b, wm = ww
        resid = []
        for k in range(1, int(round((b - a) / wm)) + 1):
            edge = (a + k * wm) / 60.0
            before = [p for p in pts if p[0] < edge]
            if before:
                resid.append(before[-1])
        if len(resid) >= 2:
            x, y = np.array([p[0] for p in resid]), np.array([p[1] for p in resid])
            slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else 0.0
            return {"slope": slope, "rise": float(y[-1] - y[0]), "start": y[0], "end": y[-1], "wave": True}
        return {"slope": 0.0, "rise": float(resid[-1][1]) if resid else 0.0, "start": None, "end": None, "wave": True}
    if len(pts) < 3:
        return {"slope": 0.0, "rise": 0.0, "start": None, "end": None}
    tail = pts[int(len(pts) * (1 - TREND_TAIL)):]
    if len(tail) < 2:
        tail = pts[-2:]
    x, y = np.array([p[0] for p in tail]), np.array([p[1] for p in tail])
    slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else 0.0
    return {"slope": slope, "rise": slope * float(np.ptp(x)), "start": y[0], "end": y[-1]}


def saturation_detail(res: dict, params: dict) -> dict:
    ratio = throughput_ratio(res["kpi"], params, res)
    tr = backlog_trend(res, params)
    strong = tr["slope"] >= STRONG_SLOPE and tr["rise"] >= STRONG_RISE
    mild = tr["slope"] >= MILD_SLOPE and tr["rise"] >= MILD_RISE
    if ratio is None:
        label = "포화" if strong else "포화 의심" if mild else "안정"
    elif ratio < RATIO_SATURATED or strong:
        label = "포화"
    elif ratio >= RATIO_STABLE and not mild:
        label = "안정"
    else:
        label = "포화 의심"
    where = "웨이브 직전 남은 대기 주문" if tr.get("wave") else "후반부 대기 주문"
    why = (f"처리율 {ratio:.0f}%" if ratio is not None else "처리율 —") + \
        f", {where} 기울기 {tr['slope']:+.2f}건/분(상승폭 {tr['rise']:+.0f}건)"
    return {"label": label, "ratio": ratio, "trend": tr, "reason": why}


def saturation(res: dict, params: dict) -> str:
    """'안정' / '포화 의심' / '포화'."""
    return saturation_detail(res, params)["label"]


# ----------------------------------------------------------------------------- 병목
def bottleneck(kpi: dict) -> str:
    """AMR·스테이션 평균 가동률 중 높은 쪽이 BUSY 이상이면 그 자원, 둘 다 낮으면 '여유'. (agent.py와 같은 규칙)"""
    amr, st = float(kpi.get(AMR_UTIL) or 0.0), float(kpi.get(STATION_UTIL) or 0.0)
    if max(amr, st) < BUSY:
        return "여유"
    return "AMR" if amr >= st else "스테이션"


# ----------------------------------------------------------------------------- 한 줄 요약
_SAT_TEXT = {"안정": "대기 주문 안정", "포화 의심": "대기 주문 증가 조짐", "포화": "대기 주문 누적(포화)"}


def extras(res: dict, params: dict) -> dict:
    """KPI 표·JSON·시나리오에 덧붙일 판단 지표."""
    sd = saturation_detail(res, params)
    return {RATIO: None if sd["ratio"] is None else round(sd["ratio"], 1),
            SATURATION: sd["label"], BOTTLENECK: bottleneck(res["kpi"])}


def headline(res: dict, params: dict) -> str:
    """예) '처리량 412건/h (도착 대비 103%) · 평균 사이클 3.2분 · 병목: 스테이션 · 대기 주문 안정'"""
    k, sd = res["kpi"], saturation_detail(res, params)
    parts = [f"처리량 {float(k.get(THROUGHPUT, 0)):,.0f}건/h"
             + (f" (도착 대비 {sd['ratio']:.0f}%)" if sd["ratio"] is not None else "")]
    if k.get(CYCLE) is not None and not (isinstance(k[CYCLE], float) and math.isnan(k[CYCLE])):
        parts.append(f"평균 사이클 {float(k[CYCLE]):.1f}분")
    parts.append(f"병목: {bottleneck(k)}")
    parts.append(_SAT_TEXT[sd["label"]])
    return " · ".join(parts)


# ----------------------------------------------------------------------------- 솔버 요약
def solver_summary(solver_stats) -> dict | None:
    """모델별 풀이 기록(sim.solver_stats)을 합침. 기록이 없으면 None."""
    if not solver_stats:
        return None
    n = sum(int(s.get("풀이 횟수", 0)) for s in solver_stats)
    fails = sum(int(s.get("실패(대체 정책 사용)", 0)) for s in solver_stats)
    tl = sum(int(s.get("시간 제한 도달", 0)) for s in solver_stats)
    avg = (sum(float(s.get("평균 풀이 시간 (ms)", 0)) * int(s.get("풀이 횟수", 0)) for s in solver_stats) / n) if n else 0.0
    mx = max((float(s.get("최대 풀이 시간 (ms)", s.get("평균 풀이 시간 (ms)", 0))) for s in solver_stats), default=0.0)
    return {"풀이 횟수": n, "평균 풀이 시간 (ms)": avg, "최대 풀이 시간 (ms)": mx,
            "시간 제한 도달 비율 (%)": 100.0 * tl / n if n else 0.0, "규칙 대체 횟수": fails}


# ----------------------------------------------------------------------------- 규칙 vs 최적화 판정
def judge(name: str, base, new, spread: float | None = None) -> str:
    """'좋아짐' / '나빠짐' / '같음'(|차이| < 1%) / '차이 불분명'(평균 차이 < 두 표준편차 합) / '—'(방향 없음·값 없음)."""
    d = direction(name)
    if d is None or not isinstance(base, (int, float)) or not isinstance(new, (int, float)):
        return "—"
    if any(isinstance(v, float) and math.isnan(v) for v in (base, new)):
        return "—"
    diff = new - base
    pct = 100.0 * diff / abs(base) if base else (0.0 if diff == 0 else math.inf)
    if abs(pct) < SAME_PCT:
        return "같음"
    if spread is not None and abs(diff) < spread:
        return "차이 불분명"
    better = diff > 0 if d == "high" else diff < 0
    return "좋아짐" if better else "나빠짐"


def mode(values) -> str:
    """가장 많이 나온 값 (병목 판정 여러 개 → 하나)."""
    c = Counter(values)
    return c.most_common(1)[0][0] if c else "—"


def kpi_rows(kpi: dict, policies: dict, extra: dict | None = None) -> list[tuple]:
    """전체 KPI 표의 (이름, 값) 목록: 판단 지표를 맨 위에, 정책에 따라 의미 없는 KPI는 뺌."""
    rows = list((extra or {}).items())
    for k, v in kpi.items():
        cond = CONDITIONAL_KPIS.get(k)
        if cond and policies.get(cond[0]) != cond[1]:
            continue
        rows.append((k, v))
    return rows


# ----------------------------------------------------------------------------- KPI 질문 답 (AI 에이전트 get_last_result)
def _fmt_value(v, digits=2) -> str:
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.{digits}f}"
    return str(v)


def kpi_lines(kpi: dict, text: str = "", n: int = 6) -> str:
    """KPI 질문에 맞는 항목. 문장과 겹치는 낱말이 가장 많은 KPI, 없으면 앞의 n개 (마크다운 목록)."""
    def words(s):
        return {w for w in s.replace("(", " ").replace(")", " ").split() if len(w) >= 2 and w != "평균"}
    score = {k: sum(w in text for w in words(k)) for k in kpi}
    best = max(score.values(), default=0)
    keys = [k for k in kpi if score[k] == best] if best else list(kpi)[:n]
    return "\n".join(f"- {k}: **{_fmt_value(kpi[k])}**" for k in keys)
