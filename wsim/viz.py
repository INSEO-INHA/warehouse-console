"""콘솔용 plotly 그림."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .palette import (AMR_COLOR, BASE_COLOR, BUSY_COLOR, POD_SCALE, SCENARIO_COLORS, STATE_COLORS,  # noqa: E402
                      STATION_COLOR)  # 모든 그림·재생이 같은 색


ZONE_COLORS = {
    "storage": "#f1f5f9",
    "receiving": "#dbeafe",
    "returns": "#fde2e2",
    "dock_in": "#cbd5e1",
    "pickpack": "#dcfce7",
    "outbound": "#fef3c7",
    "dock_out": "#cbd5e1",
}


# 구역 범례 이름 (구역 key → 이름). 도크 두 개는 같은 색이라 한 줄로
ZONE_LEGEND = [("storage", "보관구역 (격자 · 시뮬레이션)"), ("pickpack", "피킹-포장구역 (워크스테이션 벽)"),
               ("receiving", "입고구역 (검수)"), ("returns", "반품구역"), ("outbound", "출고구역"), ("dock_in", "입고·출고 도크")]


def _draw_zones(fig, zones, labels=True):
    top = max(z.y1 for z in zones)
    for z in zones:
        fig.add_shape(type="rect", x0=z.x0, x1=z.x1, y0=z.y0, y1=z.y1, layer="below",
                      fillcolor=ZONE_COLORS.get(z.key.split("_")[0] if z.key.startswith("pickpack") else z.key,
                                                "#f3f4f6"),
                      line=dict(color="#64748b", width=1.5))
        if not labels:    # 미리보기(작은 그림)는 구역 이름 없이 색만 (이름은 마우스를 올리면 보임)
            fig.add_trace(go.Scatter(x=[(z.x0 + z.x1) / 2], y=[(z.y0 + z.y1) / 2], mode="markers", showlegend=False,
                                     marker=dict(size=1, opacity=0), hovertemplate=z.label.replace("<br>", " ") + "<extra></extra>"))
        elif z.key == "storage":  # pod 위에 글자가 겹치지 않도록 보관구역 이름은 맨 위 바깥에
            fig.add_annotation(x=z.x0, y=top, text=f"<b>{z.label}</b>", showarrow=False,
                               xanchor="left", yanchor="bottom", font=dict(size=12, color="#334155"))
        elif z.key == "pickpack_B":  # 워크스테이션 표시와 겹치지 않도록 아래쪽에
            fig.add_annotation(x=(z.x0 + z.x1) / 2, y=z.y0, text=f"<b>{z.label}</b>", showarrow=False,
                               yanchor="bottom", yshift=3, font=dict(size=12, color="#334155"))
        elif z.key in ("pickpack_L", "pickpack_R"):  # 좁은 세로 띠: 두 줄로
            fig.add_annotation(x=(z.x0 + z.x1) / 2, y=(z.y0 + z.y1) / 2, text="<b>" + z.label.replace("-", "<br>") + "</b>",
                               showarrow=False, font=dict(size=12, color="#334155"))
        else:
            fig.add_annotation(x=(z.x0 + z.x1) / 2, y=(z.y0 + z.y1) / 2, text=f"<b>{z.label}</b>",
                               showarrow=False, font=dict(size=12, color="#334155"))


def _pod_heat(layout):
    d = layout.demand
    return np.array([d[list(s)].sum() if s else 0.0 for s in layout.pod_skus])


def layout_figure(layout, pod_slot=None, title="", show_robots=True, height=560, compact=False):
    """창고 레이아웃 2D 그림. compact=True면 미리보기용(작은 표식, 색 막대 없음, 범례는 아래 작은 글씨)."""
    span = max(layout.width, layout.height, 1)
    ms = max(3, min(9, round(300 / span))) if compact else 9
    pod_slot = layout.pod_slot if pod_slot is None else pod_slot
    heat = _pod_heat(layout)
    fig = go.Figure()
    zones = getattr(layout, "zones", None) or []
    if zones:
        _draw_zones(fig, zones, labels=not compact)
    occupied = set(int(s) for s in pod_slot if s >= 0)
    empty = [i for i in range(layout.n_slots) if i not in occupied]
    if empty:
        xy = layout.slot_xy[empty]
        fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", name="빈 보관 위치",
                                 marker=dict(symbol="square-open", size=ms, color="#bbbbbb"), hoverinfo="skip"))
    idx = [p for p in range(layout.n_pods) if pod_slot[p] >= 0]
    xy = layout.slot_xy[pod_slot[idx]]
    text = [f"Pod {p}<br>SKU {len(layout.pod_skus[p])}개<br>수요 비중 {heat[p] * 100:.2f}%" for p in idx]
    fig.add_trace(go.Scatter(
        x=xy[:, 0], y=xy[:, 1], mode="markers", name="Pod (색 = 담긴 SKU의 수요 합)",
        marker=dict(symbol="square", size=ms, color=heat[idx], colorscale=POD_SCALE, showscale=not compact,
                    colorbar=dict(title="수요<br>비중", thickness=12, len=0.6)),
        text=text, hoverinfo="text"))
    st = layout.station_xy
    sides = getattr(layout, "station_side", None) or ["B"] * len(st)
    out = {"B": (0, -1), "T": (0, 1), "L": (-1, 0), "R": (1, 0)}  # 벽 바깥쪽 방향
    buf = int(layout.params.get("station_buffer", 0))
    if buf:  # 스테이션 바깥쪽으로 대기 버퍼 칸 (그림에는 최대 4칸)
        bx = [x + out[sd][0] * k for (x, _), sd in zip(st, sides) for k in range(1, min(buf, 4) + 1)]
        by = [y + out[sd][1] * k for (_, y), sd in zip(st, sides) for k in range(1, min(buf, 4) + 1)]
        fig.add_trace(go.Scatter(x=bx, y=by, mode="markers", name=f"스테이션 대기 버퍼 ({buf}칸" + (", 그림은 4칸까지)" if buf > 4 else ")"),
                                 marker=dict(symbol="square-open", size=max(3, ms - 1), color=STATION_COLOR, line=dict(width=1)),
                                 hovertemplate=f"대기 버퍼 (스테이션당 pod {buf}개)<extra></extra>"))
    sym = {"B": "triangle-up", "T": "triangle-down", "L": "triangle-right", "R": "triangle-left"}
    tpos = {"B": "middle left", "T": "middle left", "L": "top center", "R": "top center"}
    fig.add_trace(go.Scatter(x=st[:, 0], y=st[:, 1], mode="markers+text", name="워크스테이션",
                             marker=dict(symbol=[sym[sd] for sd in sides], size=ms + 5 if compact else 16, color=STATION_COLOR),
                             text=None if compact else [f"WS{i}" for i in range(len(st))], textposition=[tpos[sd] for sd in sides]))
    if show_robots:
        rb = layout.robot_xy
        fig.add_trace(go.Scatter(x=rb[:, 0], y=rb[:, 1] + 0.0, mode="markers", name="AMR (시작 위치)",
                                 marker=dict(symbol="circle", size=max(5, ms) if compact else 9, color=AMR_COLOR,
                                             line=dict(color="white", width=1.2))))
    # 제목은 맨 위, 범례는 제목 바로 아래에 고정 — 범례 줄이 늘어도 아래로 자라서 제목과 겹치지 않음
    if compact:   # 미리보기: 제목·범례 없이 그림만 (범례는 layout_legend_html로 그림 아래 HTML 2열)
        fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white", paper_bgcolor="white",
                          dragmode=False, showlegend=False)
    else:
        fig.update_layout(title=dict(text=title, x=0.01, y=1 - 8 / height, yanchor="top"),
                          height=height, margin=dict(l=10, r=10, t=135, b=10),
                          legend=dict(orientation="h", yref="container", yanchor="top", y=1 - 40 / height, x=0),
                          plot_bgcolor="white", dragmode=False)  # 클릭·드래그로는 확대되지 않음 (확대는 도구 막대 버튼으로)
    if zones:
        xr = [min(z.x0 for z in zones) - 0.5, max(z.x1 for z in zones) + 0.5]
        yr = [min(z.y0 for z in zones) - 0.5, max(z.y1 for z in zones) + (0.5 if compact else 2.0)]  # 위쪽은 보관구역 이름 자리
    else:
        xr, yr = [-1, layout.width + 1], [-2, layout.height + 1]
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=bool(not zones), range=xr)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=bool(not zones), range=yr,
                     scaleanchor="x", scaleratio=1)
    return fig


def layout_extent(layout):
    """그림에 보이는 영역의 (가로, 세로) — 미리보기 높이를 폭에 맞춰 정할 때 씀(좌우 여백 없이)."""
    zones = getattr(layout, "zones", None) or []
    if zones:
        return (max(z.x1 for z in zones) - min(z.x0 for z in zones) + 1.0,
                max(z.y1 for z in zones) - min(z.y0 for z in zones) + 1.0)
    return layout.width + 2, layout.height + 3


def layout_legend_html(layout):
    """미리보기 범례 (HTML 2열): 그림에 있는 구역 + 보관 위치·Pod 수요 단계·대기 버퍼·워크스테이션·AMR."""
    keys = {z.key.split("_")[0] for z in (getattr(layout, "zones", None) or [])}
    sw = lambda css: f'<span class="lg-sw" style="{css}"></span>'   # noqa: E731
    items = [(sw(f"background:{ZONE_COLORS[k]};border:1px solid #64748b"), name) for k, name in ZONE_LEGEND
             if k in keys or (k == "dock_in" and "dock_out" in keys)]
    grad = ", ".join(f"{c} {int(t * 100)}%" for t, c in POD_SCALE)
    items += [(sw("border:1.5px solid #bbbbbb;background:#fff"), "빈 보관 위치"),
              (f'<span class="lg-grad" style="background:linear-gradient(90deg, {grad})"></span>',
               "Pod: 수요 낮음 → 높음 (담긴 SKU 수요 합)")]
    buf = int(layout.params.get("station_buffer", 0))
    if buf:
        items.append((sw(f"border:1.5px solid {STATION_COLOR};background:#fff"),
                      f"스테이션 대기 버퍼 ({buf}칸" + (", 그림은 4칸까지)" if buf > 4 else ")")))
    items += [(f'<span class="lg-tri" style="border-bottom-color:{STATION_COLOR}"></span>', "워크스테이션"),
              (f'<span class="lg-dot" style="background:{AMR_COLOR}"></span>', "AMR (시작 위치)")]
    return '<div class="lg-grid">' + "".join(f'<div{" class=wide" if "Pod:" in t else ""}>{m}<span>{t}</span></div>'
                                         for m, t in items) + "</div>"


def rank_curve_figure(demand, top_share=0.2, height=150):
    """SKU 순위별 누적 수요 곡선 (주문 미리보기): x = 수요 상위 몇 % SKU, y = 그 SKU들의 수요 합(%). 점 = 상위 top_share."""
    d = np.sort(np.asarray(demand, dtype=float))[::-1]
    n = len(d)
    x = np.concatenate([[0.0], np.arange(1, n + 1) / n * 100])
    y = np.concatenate([[0.0], np.cumsum(d) / d.sum() * 100])
    k = max(1, int(round(n * top_share)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="#d0d5dd", width=1, dash="dot"),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#5B5BD6", width=2.5), fill="tozeroy",
                             fillcolor="rgba(91,91,214,0.10)",
                             hovertemplate="상위 %{x:.0f}% SKU → 수요 %{y:.0f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[k]], y=[y[k]], mode="markers+text", marker=dict(size=8, color="#2a277f", line=dict(color="white", width=1.5)),
                             text=[f"상위 {top_share * 100:.0f}% → {y[k]:.0f}%"], textposition="bottom right",
                             textfont=dict(size=11, color="#344054"), hoverinfo="skip"))
    fig.update_layout(height=height, margin=dict(l=0, r=4, t=6, b=0), showlegend=False, plot_bgcolor="white",
                      paper_bgcolor="white", dragmode=False,
                      xaxis=dict(title=dict(text="수요 상위 SKU (%)", font=dict(size=11)), tickfont=dict(size=10), range=[0, 100],
                                 showgrid=False, ticksuffix="%"),
                      yaxis=dict(title=dict(text="누적 수요 (%)", font=dict(size=11)), tickfont=dict(size=10), range=[0, 102],
                                 gridcolor="#eef0f3", ticksuffix="%"))
    return fig


TS_SERIES = [("대기 주문(backlog)", "#e6550d", "건"), ("스테이션에 열린 주문", "#3182bd", "건"), ("유휴 AMR", "#31a354", "대")]


def timeseries_figure(samples, completions=None, T_min=None, bucket_min=5, warmup_min=None, smooth=True):
    """시간대별 상태(개수). smooth=True면 1분 이동평균 선, False면 원본. 범례를 눌러 시리즈를 켜고 끔.
    completions를 주면(예전 호출) 보조 축에 시간당 완료 주문도 그림. 시나리오 결과 화면은 completion_rate_figure로 따로 그림."""
    df = pd.DataFrame(samples)
    fig = go.Figure()
    step = float(np.median(np.diff(df["t_min"]))) if len(df) > 2 else 1.0
    win = max(3, int(round(1.0 / step))) if step > 0 else 3     # 1분 또는 3포인트 중 긴 창 (샘플 간격이 1분이면 3분)
    for col, color, unit in TS_SERIES:
        y = df[col].rolling(win, min_periods=1, center=True).mean() if smooth and win > 1 else df[col]
        fig.add_trace(go.Scatter(x=df["t_min"], y=y, name=f"{col} ({unit})", mode="lines", line=dict(color=color, width=2),
                                 hovertemplate="%{x:.1f}분: %{y:.1f}" + unit + "<extra>" + col + "</extra>"))
    lay = {}
    if completions is not None and T_min:
        edges = np.arange(0, T_min + bucket_min, bucket_min)
        cnt, _ = np.histogram(np.array(completions) / 60.0, bins=edges)
        fig.add_trace(go.Scatter(x=edges[:-1] + bucket_min / 2, y=cnt * (60 / bucket_min), yaxis="y2",
                                 name=f"시간당 완료 주문 ({bucket_min}분 구간, 오른쪽 축)", mode="lines+markers",
                                 line=dict(color="#6b7280", width=2, dash="dot"), marker=dict(size=8),
                                 hovertemplate="%{x:.0f}분 구간: %{y:.0f} 주문/시간<extra></extra>"))
        lay["yaxis2"] = dict(title="완료 주문/시간", overlaying="y", side="right", rangemode="tozero", showgrid=False)
    if warmup_min:
        fig.add_vrect(x0=0, x1=warmup_min, fillcolor="#e5e7eb", opacity=0.35, line_width=0,
                      annotation_text="워밍업", annotation_position="top left")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=95, b=10), xaxis_title="시간(분)",
                      yaxis=dict(title="개수", rangemode="tozero", gridcolor="#eef0f3"), plot_bgcolor="white",
                      title=dict(text="시간대별 상태" + (f" (이동평균 {win * step:.0f}분)" if smooth else " (원본)"), y=0.97, yanchor="top"),
                      hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="범례를 눌러 켜고 끔 · "), **lay)
    return fig


def completion_rate_figure(completions, T_min, bucket_min=5, warmup_min=None, height=240):
    """시간당 완료 주문 (bucket_min분 구간) — 시간대별 상태와 단위가 달라 따로 그린 작은 그림."""
    edges = np.arange(0, T_min + bucket_min, bucket_min)
    cnt, _ = np.histogram(np.array(completions) / 60.0, bins=edges)
    fig = go.Figure(go.Bar(x=edges[:-1] + bucket_min / 2, y=cnt * (60 / bucket_min), marker_color="#6366f1",
                           marker=dict(cornerradius=3), width=bucket_min * 0.85,
                           hovertemplate="%{x:.0f}분 구간: %{y:.0f} 주문/시간<extra></extra>"))
    if warmup_min:
        fig.add_vrect(x0=0, x1=warmup_min, fillcolor="#e5e7eb", opacity=0.35, line_width=0,
                      annotation_text="워밍업", annotation_position="top left")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="시간(분)", plot_bgcolor="white",
                      yaxis=dict(title="주문/시간", rangemode="tozero", gridcolor="#eef0f3"),
                      title=dict(text=f"시간당 완료 주문 ({bucket_min}분 구간)", y=0.95, yanchor="top"))
    return fig


def state_share_bars(share, title="AMR 상태 비율 (워밍업 이후)", height=300):
    """AMR 시간 구성: 상태별 가로 막대 (2D 재생·간트와 같은 상태 색)."""
    items = sorted(share.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(y=[k for k, _ in items], x=[100 * v for _, v in items], orientation="h",
                           marker_color=[STATE_COLORS.get(k, "#999") for k, _ in items],
                           text=[f"{100 * v:.0f}%" for _, v in items], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=30, t=40, b=10), title=title, plot_bgcolor="white",
                      xaxis=dict(range=[0, 100], title="% (AMR 시간)", gridcolor="#eef0f3"))
    return fig


def pod_distance_figure(samples):
    """Pod 배치 변화: 보관 중인 pod의 가장 가까운 스테이션까지 평균 거리 추이 (같은 단위라 한 축)."""
    df = pd.DataFrame(samples)
    fig = go.Figure()
    for col, color in [("회전율 가중 Pod 평균 거리(칸)", "#e6550d"), ("Pod 평균 거리(칸)", "#3182bd")]:
        if col in df:
            fig.add_trace(go.Scatter(x=df["t_min"], y=df[col], name=col, mode="lines", line=dict(color=color, width=2),
                                     hovertemplate="%{x:.0f}분: %{y:.2f}칸<extra>" + col + "</extra>"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=75, b=10), xaxis_title="시간(분)", yaxis_title="칸",
                      title=dict(text="Pod의 스테이션까지 평균 거리 추이", y=0.97, yanchor="top"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      plot_bgcolor="white", yaxis=dict(gridcolor="#eef0f3", rangemode="tozero"))
    return fig


def completions_figure(completions, T_min, bucket_min=5):
    edges = np.arange(0, T_min + bucket_min, bucket_min)
    cnt, _ = np.histogram(np.array(completions) / 60.0, bins=edges)
    fig = go.Figure(go.Bar(x=edges[:-1] + bucket_min / 2, y=cnt * (60 / bucket_min), marker_color="#3182bd",
                           hovertemplate="%{x:.0f}분: %{y:.0f} 주문/시간<extra></extra>"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="시간(분)",
                      yaxis_title="주문/시간", title=f"{bucket_min}분 단위 처리량")
    return fig


def state_share_figure(share):
    fig = go.Figure()
    for st, v in share.items():
        fig.add_trace(go.Bar(y=["AMR 시간"], x=[v * 100], name=st, orientation="h",
                             marker_color=STATE_COLORS.get(st, "#999"),
                             hovertemplate=f"{st}: %{{x:.1f}}%<extra></extra>"))
    fig.update_layout(barmode="stack", height=170, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(range=[0, 100], title="%"), legend=dict(orientation="h", y=-0.6),
                      title="AMR 시간 구성 (워밍업 이후)")
    return fig


def bar_figure(values, prefix, title, color="#3182bd", height=280, busy=None):
    """가동률 막대. busy(병목 기준선)를 넘는 막대만 주황으로."""
    colors = [BUSY_COLOR if busy is not None and v >= busy else color for v in values]
    fig = go.Figure(go.Bar(x=[f"{prefix}{i}" for i in range(len(values))], y=values, marker_color=colors,
                           hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    if busy is not None:   # 병목 기준선
        fig.add_hline(y=busy, line=dict(color="#dc2626", width=1, dash="dash"),
                      annotation_text=f"병목 기준 {busy:g}%", annotation_position="top left")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(range=[0, 100], title="%"),
                      title=title, plot_bgcolor="white")
    return fig


def gantt_figure(log, t0_min, t1_min, n_robots, max_robots=30):
    t0, t1 = t0_min * 60, t1_min * 60
    rows = [(r, s, max(a, t0), min(b, t1)) for r, s, a, b in log if b > t0 and a < t1 and r < max_robots]
    # 일이 없는 구간을 '유휴'로 채워 빈 칸이 '데이터 없음'으로 보이지 않게
    busy = {}
    for r, _, a, b in rows:
        busy.setdefault(r, []).append((a, b))
    idle = []
    for r in range(min(n_robots, max_robots)):
        cur = t0
        for a, b in sorted(busy.get(r, [])):
            if a > cur + 1e-6:
                idle.append((r, "유휴", cur, a))
            cur = max(cur, b)
        if cur < t1 - 1e-6:
            idle.append((r, "유휴", cur, t1))
    rows = idle + rows
    fig = go.Figure()
    for st, color in STATE_COLORS.items():
        sel = [x for x in rows if x[1] == st]
        if not sel:
            continue
        fig.add_trace(go.Bar(
            y=[f"AMR {r}" for r, *_ in sel], x=[(b - a) / 60 for *_, a, b in sel],
            base=[a / 60 for *_, a, _b in sel], orientation="h", name=st, marker_color=color,
            hovertemplate="%{y} " + st + "<br>%{base:.2f}분 ~ %{customdata:.2f}분<extra></extra>",
            customdata=[b / 60 for *_, b in sel]))
    n = min(n_robots, max_robots)
    # 제목은 맨 위, 범례(상태 색)는 제목 아래 별도 줄 → 위쪽 여백(t)을 넉넉히 둬 서로 겹치지 않게
    fig.update_layout(barmode="overlay", height=max(290, 24 * n + 130), margin=dict(l=10, r=10, t=90, b=10),
                      xaxis=dict(title="시간(분)", range=[t0_min, t1_min]),
                      yaxis=dict(categoryorder="array", categoryarray=[f"AMR {r}" for r in reversed(range(n))]),
                      title=dict(text="AMR 작업 간트차트", x=0, xanchor="left", y=1, yref="container", yanchor="top",
                                 pad=dict(t=12, l=4)),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1, yanchor="bottom", yref="paper"))
    return fig


def static_bar_figure(df):
    colors = ["#e6550d" if k == "솔버" else "#3182bd" for k in df["종류"]]
    fig = go.Figure(go.Bar(x=df["계획 makespan (초)"], y=df["방법"], orientation="h", marker_color=colors,
                           text=[f"{v:.1f}" for v in df["계획 makespan (초)"]], textposition="outside"))
    fig.update_layout(height=60 + 38 * len(df), margin=dict(l=10, r=40, t=30, b=10),
                      yaxis=dict(autorange="reversed"), xaxis_title="계획 makespan (초, 작을수록 좋음)",
                      title="방법별 계획 makespan")
    return fig


def loads_figure(robot_loads, station_loads, makespan):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"AMR {i}" for i in range(len(robot_loads))], y=robot_loads, name="로봇 부하",
                         marker_color="#3182bd"))
    fig.add_trace(go.Bar(x=[f"WS{i}" for i in range(len(station_loads))], y=station_loads, name="스테이션 부하",
                         marker_color="#31a354"))
    fig.add_hline(y=makespan, line_dash="dash", line_color="#e6550d", annotation_text="makespan")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="초", title="자원별 부하")
    return fig


def sweep_figure(df, x, y, color, title, ytitle):
    fig = go.Figure()
    for name, g in df.groupby(color, sort=False):
        g = g.sort_values(x)
        fig.add_trace(go.Scatter(x=g[x], y=g[y + "_mean"], name=str(name), mode="lines+markers",
                                 error_y=dict(type="data", array=g[y + "_std"], visible=True)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), xaxis_title=x, yaxis_title=ytitle,
                      title=title, legend=dict(orientation="h", y=-0.25))
    return fig


def scenario_bar_figure(names, values, kpi):
    """저장된 시나리오별 KPI 하나 (한 계열이라 범례 없이 제목이 이름을 말함)."""
    fig = go.Figure(go.Bar(x=names, y=values, marker=dict(color="#3182bd", cornerradius=4),
                           text=[f"{v:,.1f}" for v in values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}<br>" + kpi + ": %{y:,.2f}<extra></extra>"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), title=kpi, bargap=0.45,
                      yaxis=dict(gridcolor="#eef0f3", rangemode="tozero"), plot_bgcolor="white", showlegend=False)
    return fig


# ------------------------------------------------------------------ 두 시나리오 비교 (📊 시나리오 비교 → 🆚)
PAIR_COLORS = ("#3182bd", "#e6550d")   # A = 파랑, B = 주황 (두 그림에서 같은 색)
VERDICT_COLORS = {"좋아짐": "#31a354", "나빠짐": "#de2d26", "같음": "#9ca3af", "차이 불분명": "#f59e0b", "—": "#9ca3af"}


def pair_diff_figure(kpis, pcts, verdicts, name_a, name_b):
    """KPI별 차이(%) 가로 막대. 색 = 판정(좋아짐 초록·나빠짐 빨강·같음/방향 없음 회색)."""
    fig = go.Figure(go.Bar(y=kpis, x=pcts, orientation="h",
                           marker=dict(color=[VERDICT_COLORS.get(v, "#9ca3af") for v in verdicts], cornerradius=4),
                           text=[f"{p:+.1f}% · {v}" for p, v in zip(pcts, verdicts)], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    lim = max([abs(p) for p in pcts] + [5.0]) * 1.35
    fig.add_vline(x=0, line_color="#6b7280", line_width=1)
    fig.update_layout(height=70 + 34 * len(kpis), margin=dict(l=10, r=10, t=60, b=10), plot_bgcolor="white",
                      xaxis=dict(title=f"'{name_b}'의 차이 (%, '{name_a}' 기준)", range=[-lim, lim], gridcolor="#eef0f3",
                                 zeroline=False),
                      yaxis=dict(autorange="reversed"),
                      title=dict(text="KPI 차이 (색: 판정)", x=0, xanchor="left"))
    return fig


def pair_backlog_figure(sa, sb, name_a, name_b, warmup_min=None, col="대기 주문(backlog)"):
    """시간대별 대기 주문(backlog) 두 시나리오 겹쳐 보기."""
    fig = go.Figure()
    for s, name, color in ((sa, name_a, PAIR_COLORS[0]), (sb, name_b, PAIR_COLORS[1])):
        df = pd.DataFrame(s)
        if col in df:
            fig.add_trace(go.Scatter(x=df["t_min"], y=df[col], name=name, mode="lines", line=dict(color=color, width=2),
                                     hovertemplate="%{x:.0f}분: %{y:.0f}건<extra>" + name + "</extra>"))
    if warmup_min:
        fig.add_vrect(x0=0, x1=warmup_min, fillcolor="#e5e7eb", opacity=0.35, line_width=0,
                      annotation_text="워밍업", annotation_position="top left")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=80, b=10), plot_bgcolor="white", hovermode="x unified",
                      xaxis_title="시간(분)", yaxis=dict(title="대기 주문 (건)", rangemode="tozero", gridcolor="#eef0f3"),
                      title=dict(text="시간대별 대기 주문", x=0, xanchor="left", y=0.97, yanchor="top"),
                      legend=dict(orientation="h", x=0, yanchor="bottom", y=1.02))
    return fig


def pair_station_figure(ua, ub, name_a, name_b, busy=None):
    """스테이션별 가동률 두 시나리오 나란히 (스테이션 수가 달라도 됨)."""
    fig = go.Figure()
    for u, name, color in ((ua, name_a, PAIR_COLORS[0]), (ub, name_b, PAIR_COLORS[1])):
        fig.add_trace(go.Bar(x=[f"WS{i}" for i in range(len(u))], y=list(u), name=name,
                             marker=dict(color=color, cornerradius=4), hovertemplate="%{x}: %{y:.1f}%<extra>" + name + "</extra>"))
    if busy:
        fig.add_hline(y=busy, line_dash="dash", line_color="#6b7280", annotation_text=f"병목 기준 {busy:g}%",
                      annotation_position="top left")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, height=340, plot_bgcolor="white",
                      margin=dict(l=10, r=10, t=80, b=10), yaxis=dict(title="가동률 (%)", range=[0, 105], gridcolor="#eef0f3"),
                      title=dict(text="스테이션별 가동률", x=0, xanchor="left", y=0.97, yanchor="top"),
                      legend=dict(orientation="h", x=0, yanchor="bottom", y=1.02))
    return fig



# ----------------------------------------------------------------------------- 시나리오 N개 비교 (기준 = 회색, 나머지 = 포인트 색)
def scenario_colors(n):
    """비교 그림 색: 0번(기준) 회색, 나머지는 콘솔 포인트 색 순서."""
    return [BASE_COLOR] + [SCENARIO_COLORS[i % len(SCENARIO_COLORS)] for i in range(n - 1)]


def compare_diff_figure(kpis, series, verdicts, clip=100.0):
    """기준 대비 KPI 차이(%) 가로 막대. series: [(시나리오 이름, [차이% ...]), ...], verdicts: 같은 모양의 판정.
    막대 색 = 판정(좋아짐 초록 · 나빠짐 빨강 · 그 외 회색). |차이|가 clip을 넘으면 축은 ±clip에서 자르고 끝에 실제 값을 씀."""
    vc = {"좋아짐": "#16a34a", "나빠짐": "#dc2626"}
    fig = go.Figure()
    for (name, pcts), vs in zip(series, verdicts):
        shown = [max(-clip, min(clip, p)) if p is not None else None for p in pcts]
        text = [("" if p is None else f"{p:+.1f}%" + (" ▸" if abs(p) > clip else "")) for p in pcts]
        fig.add_trace(go.Bar(y=kpis, x=shown, orientation="h", name=name, text=text, textposition="outside",
                             cliponaxis=False, marker=dict(color=[vc.get(v, "#cbd5e1") for v in vs], cornerradius=3,
                                                           line=dict(color="#ffffff", width=1)),
                             customdata=[p if p is not None else float("nan") for p in pcts],
                             hovertemplate="%{y}<br>" + name + ": %{customdata:+.1f}%<extra></extra>"))
    big = max([abs(p) for _, ps in series for p in ps if p is not None] + [5.0])
    lim = min(clip, big) * 1.25
    fig.update_layout(barmode="group", height=60 + 34 * len(kpis) * max(1, len(series)), plot_bgcolor="white",
                      margin=dict(l=10, r=60, t=40, b=10), showlegend=len(series) > 1,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                      title=dict(text="기준 대비 KPI 차이 (%) — 성과 KPI만" + (f", ±{clip:g}%에서 자름" if big > clip else ""),
                                 y=0.98, yanchor="top"),
                      xaxis=dict(range=[-lim, lim], zeroline=True, zerolinecolor="#94a3b8", gridcolor="#eef0f3", title="%"),
                      yaxis=dict(autorange="reversed"))
    return fig


def compare_line_figure(series, col="대기 주문(backlog)", title="시간대별 대기 주문", unit="건", warmup_min=None):
    """시나리오별 시간대 선 겹쳐 그리기. series: [(이름, samples), ...] (0번 = 기준)."""
    fig = go.Figure()
    for (name, samples), color in zip(series, scenario_colors(len(series))):
        df = pd.DataFrame(samples)
        if col not in df:
            continue
        fig.add_trace(go.Scatter(x=df["t_min"], y=df[col], name=name, mode="lines",
                                 line=dict(color=color, width=2.5 if color == BASE_COLOR else 2),
                                 hovertemplate="%{x:.1f}분: %{y:.0f}" + unit + "<extra>" + name + "</extra>"))
    if warmup_min:
        fig.add_vrect(x0=0, x1=warmup_min, fillcolor="#e5e7eb", opacity=0.35, line_width=0,
                      annotation_text="워밍업", annotation_position="top left")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=70, b=10), plot_bgcolor="white", xaxis_title="시간(분)",
                      yaxis=dict(title=unit, rangemode="tozero", gridcolor="#eef0f3"), hovermode="x unified",
                      title=dict(text=title, y=0.97, yanchor="top"), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def compare_ecdf_figure(series, title="주문 사이클 타임 분포 (누적)"):
    """시나리오별 주문 사이클 타임 누적분포. series: [(이름, [분, ...]), ...]. 왼쪽 위로 붙을수록 빠름."""
    fig = go.Figure()
    for (name, vals), color in zip(series, scenario_colors(len(series))):
        v = np.sort(np.asarray([x for x in vals if x == x], dtype=float))
        if not v.size:
            continue
        y = np.arange(1, v.size + 1) / v.size * 100
        fig.add_trace(go.Scatter(x=v, y=y, name=name, mode="lines", line=dict(color=color, width=2.5, shape="hv"),
                                 hovertemplate="%{x:.2f}분 이내: %{y:.0f}%<extra>" + name + "</extra>"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=70, b=10), plot_bgcolor="white",
                      xaxis=dict(title="사이클 타임(분)", rangemode="tozero", gridcolor="#eef0f3"),
                      yaxis=dict(title="완료 주문 비율 (%)", range=[0, 100], gridcolor="#eef0f3"),
                      title=dict(text=title, y=0.97, yanchor="top"), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def compare_bar_figure(names, values, title, unit, errors=None, digits=1):
    """시나리오별 값 막대(기준 회색). errors가 있으면 95% 신뢰구간 막대."""
    fig = go.Figure(go.Bar(x=names, y=values, marker=dict(color=scenario_colors(len(names)), cornerradius=4),
                           text=[f"{v:,.{digits}f}" if v == v and v is not None else "—" for v in values],
                           textposition="outside", cliponaxis=False,
                           error_y=dict(type="data", array=errors, visible=True, color="#475569") if errors else None,
                           hovertemplate="%{x}: %{y:,." + str(digits) + "f} " + unit + "<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white", showlegend=False,
                      yaxis=dict(title=unit, rangemode="tozero", gridcolor="#eef0f3"),
                      title=dict(text=title, y=0.95, yanchor="top"))
    return fig
