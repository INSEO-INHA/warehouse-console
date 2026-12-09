"""RMFS 움직임 재생: 시뮬레이션 결과(AMR 구간 기록)를 브라우저 애니메이션으로 다시 보여 줌.

시뮬레이션을 다시 돌리지 않고 `run_simulation` 결과의 `segs`(AMR별 상태 구간과 이동 경로)와
`pod_ev`(pod 들기·내려놓기)만 재생하므로, 화면에서 보는 움직임과 KPI는 같은 실행에서 나온 것입니다.

    html = replay_html(result, t0_s=600, t1_s=1200)   # 10~20분 구간
    st.iframe(html, height=REPLAY_HEIGHT)

3D 보기(replay_html_3d)는 같은 데이터를 Three.js로 그린다(replay_player_3d.html). Three.js를 CDN에서 불러오므로
인터넷 연결이 필요하고, 불러오지 못하면 플레이어에 안내 문구가 뜬다.
"""
from __future__ import annotations

import bisect
import json
from pathlib import Path

import numpy as np

from ..palette import STATE_COLORS

from .sim import ROBOT_STATES

MAX_SEGS = 60000    # 브라우저에 넘길 구간 기록 상한 (넘으면 구간 뒤쪽을 자름)
REPLAY_HEIGHT = 900
LAYOUT3D_HEIGHT = 800   # 레이아웃 3D 보기(재생 바 없음) iframe 높이
_TEMPLATE = Path(__file__).with_name("replay_player.html")
_TEMPLATE_3D = Path(__file__).with_name("replay_player_3d.html")
_IDX = {s: i for i, s in enumerate(ROBOT_STATES)}


def _r(v, nd=2):
    return round(float(v), nd)


def replay_payload(res: dict, t0_s: float, t1_s: float) -> dict:
    """[t0_s, t1_s] 구간 재생에 필요한 데이터. 구간 시작 시점의 pod·AMR 위치는 그 이전 기록으로 계산."""
    L, p = res["layout"], res["layout"].params
    pod_slot = L.pod_slot.astype(int).copy()
    for t, pod, slot in res["pod_ev"]:
        if t <= t0_s:
            pod_slot[pod] = slot
    robot_xy = L.robot_xy.astype(float).copy()
    last_end = np.full(len(robot_xy), -1.0)
    shown = []
    for sg in sorted(res["segs"], key=lambda s: s[2]):
        r, st, a, b = sg[0], sg[1], sg[2], sg[3]
        if b <= t0_s:                     # 구간 전에 끝남 → 시작 위치에만 반영
            if b >= last_end[r]:
                last_end[r] = b
                robot_xy[r] = sg[7][-1][1:]
        elif a < t1_s:
            shown.append(sg)
    truncated = len(shown) > MAX_SEGS
    if truncated:
        shown = shown[:MAX_SEGS]
        t1_s = min(t1_s, shown[-1][2])
    segs = [[r, _IDX.get(st, 0), _r(a), _r(b), int(pod), int(tgt), int(n)]
            + [v for pt in pts for v in (_r(pt[0]), _r(pt[1]), _r(pt[2]))]
            for r, st, a, b, pod, tgt, n, pts in shown]
    pod_ev = [[_r(t), int(pod), int(slot)] for t, pod, slot in res["pod_ev"] if t0_s < t <= t1_s]

    heat = np.array([L.demand[list(s)].sum() if s else 0.0 for s in L.pod_skus])
    done = sorted(res["completions"])
    arrivals = res.get("arrivals", [])
    samples = [[_r(s["t_min"] * 60, 1), s["대기 주문(backlog)"], s["스테이션에 열린 주문"]]
               for s in res["samples"]]
    zones = [[z.key, z.label.replace("<br>", " "), z.x0, z.x1, z.y0, z.y1] for z in getattr(L, "zones", [])]
    return {
        "t0": float(t0_s), "t1": float(t1_s), "truncated": truncated,
        "warmup": float(p["warmup_minutes"]) * 60,
        "width": int(L.width), "height": int(L.height), "zones": zones,
        "cellSize": float(p.get("cell_size", 1.0)),   # 3D 보기에서 한 칸의 크기(m). 2D 플레이어는 쓰지 않음
        "slots": L.slot_xy.astype(int).tolist(), "stations": L.station_xy.astype(int).tolist(),
        "stationSide": list(getattr(L, "station_side", []) or ["B"] * len(L.station_xy)),
        "buffer": int(p.get("station_buffer", 0)),
        "states": ROBOT_STATES,
        "stateColors": STATE_COLORS,   # 상태 비율 막대·간트차트와 같은 색 (wsim/palette.py)
        "podSlot": pod_slot.tolist(), "podHeat": np.round(heat / max(heat.max(), 1e-12), 3).tolist(),
        "robotXY": np.round(robot_xy, 2).tolist(),
        "segs": segs, "podEv": pod_ev,
        # 구간 이전 누적 수 + 구간 안 시각 목록 (화면 카운터용)
        "doneBefore": bisect.bisect_right(done, t0_s), "done": [round(d, 1) for d in done if t0_s < d <= t1_s],
        "arrBefore": bisect.bisect_right(arrivals, t0_s),
        "arr": [round(a, 1) for a in arrivals if t0_s < a <= t1_s],
        "samples": samples,
    }


def _fill(template: Path, res: dict, t0_s: float, t1_s: float) -> str:
    data = json.dumps(replay_payload(res, t0_s, t1_s), ensure_ascii=False, separators=(",", ":"))
    return template.read_text(encoding="utf-8").replace("/*__DATA__*/null", data.replace("</", "<\\/"))


def replay_html(res: dict, t0_s: float, t1_s: float) -> str:
    return _fill(_TEMPLATE, res, t0_s, t1_s)


def replay_html_3d(res: dict, t0_s: float, t1_s: float) -> str:
    """같은 재생 데이터를 3D(Three.js)로 그리는 HTML. 인터넷 연결 필요(CDN)."""
    return _fill(_TEMPLATE_3D, res, t0_s, t1_s)


def layout_payload(layout) -> dict:
    """시뮬레이션 전 레이아웃만 3D로 보여 줄 데이터. 재생 데이터와 같은 모양에 AMR 기록만 비어 있음(static=True)."""
    res = {"layout": layout, "pod_ev": [], "segs": [], "completions": [], "arrivals": [], "samples": []}
    d = replay_payload(res, 0.0, 0.0)
    d.update(static=True, nPods=int(layout.n_pods), nSlots=int(len(layout.slot_xy)))
    return d


def layout_html_3d(layout) -> str:
    """생성된 레이아웃을 3D로 보여 주는 HTML(재생 없음, AMR은 시작 위치). 인터넷 연결 필요(CDN)."""
    data = json.dumps(layout_payload(layout), ensure_ascii=False, separators=(",", ":"))
    return _TEMPLATE_3D.read_text(encoding="utf-8").replace("/*__DATA__*/null", data.replace("</", "<\\/"))
