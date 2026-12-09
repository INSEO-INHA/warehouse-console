"""정적 계획 모드: 주문 묶음 하나를 고정하고 Gurobi 최적해 vs 휴리스틱을 비교.

문제(완화된 작업 할당 모델)
- 시각 0에 주문 N개가 있고, 주문은 스테이션에 순환 배정되어 있다.
- 각 라인은 그 SKU가 들어 있는 pod 하나로 처리해야 한다 (라인별 후보: 스테이션에서 가까운 pod K개).
- pod 방문(pod, 스테이션) 하나 = AMR 왕복 1회. 방문 시간 = 왕복 이동 + 들기/내리기 2회 + 도착·이탈 처리.
- 로봇 부하 = 맡은 방문 시간의 합,
  스테이션 부하 = Σ 도착·이탈 처리 + 라인 수 × 라인당 피킹 시간 (스테이션당 작업자 1명, 라인당 수량 1개).
- 목적: 계획 makespan = max(로봇 부하, 스테이션 부하) 최소화.
  (방문 순서, 스테이션 대기, 방문 사이 빈차 이동은 무시한 '부하 균형' 모델입니다.)

같은 후보 집합·같은 평가식으로 휴리스틱과 MILP를 계산하므로 gap 비교가 공정합니다.
"""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass

import numpy as np

from ..orders import generate_batch
from ..solver import gurobi_ok, gurobi_status, is_size_limit_error, new_model, RESTRICTED_LIMIT


@dataclass
class StaticInstance:
    layout: object
    lines: list            # [(sku, station)]
    cands: list            # 라인별 후보 pod 목록
    n_robots: int
    trip: dict             # (p, s) -> 방문 시간(초)
    handling: float
    pick: float
    n_orders: int
    line_time: list = None  # 라인별 피킹 시간(초). 없으면 모두 pick

    def __post_init__(self):
        if self.line_time is None:
            self.line_time = [self.pick] * len(self.lines)


def make_instance(layout, params, n_orders, n_robots, cand_k=5, seed=0) -> StaticInstance:
    rng = np.random.default_rng(int(seed))
    orders = generate_batch(rng, layout.demand, n_orders, params["mean_lines"], params["max_lines"])
    S = len(layout.station_xy)
    lines = [(sku, o.id % S) for o in orders for sku in o.skus]
    cell, v, lift = params["cell_size"], params["robot_speed"], params["lift_time"]

    def d(p, s):
        a, b = layout.slot_xy[layout.pod_slot[p]], layout.station_xy[s]
        return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))

    cands, trip = [], {}
    for sku, s in lines:
        pods = sorted(layout.sku_pods[sku], key=lambda p: (d(p, s), p))[:cand_k]
        cands.append(pods)
        for p in pods:
            trip[p, s] = 2 * d(p, s) * cell / v + 2 * lift + params["handling_time"]
    return StaticInstance(layout, lines, cands, int(n_robots), trip,
                          float(params["handling_time"]), float(params["pick_time"]), int(n_orders))


def evaluate(inst: StaticInstance, visits: dict, assign: dict) -> dict:
    """visits: {(p, s): [line idx]}, assign: {(p, s): robot}"""
    covered = collections.Counter(l for ls in visits.values() for l in ls)
    if set(covered) != set(range(len(inst.lines))) or any(c != 1 for c in covered.values()):
        raise ValueError("모든 라인이 정확히 한 번씩 처리되지 않았습니다.")
    S = len(inst.layout.station_xy)
    rl = np.zeros(inst.n_robots)
    sl = np.zeros(S)
    for (p, s), ls in visits.items():
        rl[assign[p, s]] += inst.trip[p, s]
        sl[s] += inst.handling + sum(inst.line_time[l] for l in ls)
    travel = sum(inst.trip[k] for k in visits)
    return {"makespan": float(max(rl.max(), sl.max())), "robot_loads": rl.tolist(),
            "station_loads": sl.tolist(), "n_visits": len(visits), "sum_trip": float(travel)}


# --------------------------------------------------------------- 휴리스틱: Pod(방문) 선택
def pods_nearest(inst):
    visits = collections.defaultdict(list)
    for i, ((sku, s), pods) in enumerate(zip(inst.lines, inst.cands)):
        p = min(pods, key=lambda q: inst.trip[q, s])
        visits[p, s].append(i)
    return dict(visits)


def _greedy_cover(inst, score):
    visits = {}
    by_station = collections.defaultdict(set)
    for i, (_, s) in enumerate(inst.lines):
        by_station[s].add(i)
    for s, remaining in by_station.items():
        while remaining:
            cov = collections.defaultdict(list)
            for i in remaining:
                for p in inst.cands[i]:
                    cov[p].append(i)
            p, ls = max(cov.items(), key=lambda kv: (score(len(kv[1]), inst.trip[kv[0], s]), -inst.trip[kv[0], s], -kv[0]))
            visits[p, s] = ls
            remaining -= set(ls)
    return visits


def pods_max_cover(inst):
    return _greedy_cover(inst, lambda n, t: n)


def pods_efficiency(inst):
    return _greedy_cover(inst, lambda n, t: n / (t + inst.handling + inst.pick * n))


# --------------------------------------------------------------- 휴리스틱: 로봇 배정
def robots_round_robin(inst, visits):
    return {k: i % inst.n_robots for i, k in enumerate(visits)}


def robots_lpt(inst, visits):
    load = np.zeros(inst.n_robots)
    out = {}
    for k in sorted(visits, key=lambda k: -inst.trip[k]):
        r = int(load.argmin())
        out[k] = r
        load[r] += inst.trip[k]
    return out


STATIC_POD = {
    "nearest": ("라인별 최근접 Pod", pods_nearest),
    "max_cover": ("최대 커버 (Greedy)", pods_max_cover),
    "efficiency": ("커버 효율 (라인/시간) Greedy", pods_efficiency),
}
STATIC_ROBOT = {
    "round_robin": ("순환 배정", robots_round_robin),
    "lpt": ("LPT (긴 작업 먼저, 덜 바쁜 로봇에)", robots_lpt),
}


def run_heuristic(inst, pod_key, robot_key):
    t0 = time.perf_counter()
    visits = STATIC_POD[pod_key][1](inst)
    assign = STATIC_ROBOT[robot_key][1](inst, visits)
    ev = evaluate(inst, visits, assign)
    ev["time_ms"] = 1000 * (time.perf_counter() - t0)
    ev["visits"], ev["assign"] = visits, assign
    return ev


# --------------------------------------------------------------- Gurobi MILP
def solve_milp(inst, time_limit=30.0, warm_start=None) -> dict:
    if not gurobi_ok():
        return {"ok": False, "message": gurobi_status()["message"]}
    import gurobipy as gp
    from gurobipy import GRB
    S, R = len(inst.layout.station_xy), inst.n_robots
    keys = sorted({(p, s) for i, (_, s) in enumerate(inst.lines) for p in inst.cands[i]})
    pick_s = collections.Counter()
    for (_, s), t in zip(inst.lines, inst.line_time):
        pick_s[s] += t
    n_vars = len(keys) * (1 + R) + sum(len(c) for c in inst.cands) + 1
    status = gurobi_status()
    if status["restricted"] and n_vars > RESTRICTED_LIMIT:
        return {"ok": False, "n_vars": n_vars,
                "message": f"모델 변수 {n_vars}개로 제한 라이선스 한도({RESTRICTED_LIMIT})를 넘습니다. "
                           f"주문 수·로봇 수·후보 pod 수를 줄이거나 학술 라이선스를 사용하세요."}
    try:
        m = new_model("static_plan")
        m.Params.TimeLimit = time_limit
        y = {k: m.addVar(vtype=GRB.BINARY, name=f"y[{k[0]},{k[1]}]") for k in keys}
        z = {(k, r): m.addVar(vtype=GRB.BINARY) for k in keys for r in range(R)}
        w = {(i, p): m.addVar(vtype=GRB.BINARY) for i in range(len(inst.lines)) for p in inst.cands[i]}
        C = m.addVar(lb=0.0, name="makespan")
        for i, (_, s) in enumerate(inst.lines):
            m.addConstr(gp.quicksum(w[i, p] for p in inst.cands[i]) == 1)
            for p in inst.cands[i]:
                m.addConstr(w[i, p] <= y[p, s])
        for k in keys:
            m.addConstr(gp.quicksum(z[k, r] for r in range(R)) == y[k])
        load = [gp.quicksum(inst.trip[k] * z[k, r] for k in keys) for r in range(R)]
        for r in range(R):
            m.addConstr(C >= load[r])
            if r + 1 < R:
                m.addConstr(load[r] >= load[r + 1])  # 대칭 제거
        for s in range(S):
            m.addConstr(C >= gp.quicksum(inst.handling * y[k] for k in keys if k[1] == s)
                        + pick_s.get(s, 0.0))
        m.setObjective(C + 1e-4 * gp.quicksum(inst.trip[k] * y[k] for k in keys), GRB.MINIMIZE)

        if warm_start is not None:
            vis, asg = warm_start["visits"], warm_start["assign"]
            # 대칭 제거 제약과 맞도록 부하가 큰 로봇부터 0,1,2... 로 번호 재지정
            loads = collections.Counter()
            for k, r in asg.items():
                loads[r] += inst.trip[k]
            remap = {r: j for j, (r, _) in enumerate(sorted(((r, loads[r]) for r in range(R)), key=lambda x: -x[1]))}
            for k in keys:
                y[k].Start = 1.0 if k in vis else 0.0
                for r in range(R):
                    z[k, r].Start = 1.0 if (k in asg and remap[asg[k]] == r) else 0.0
            for (p, s), ls in vis.items():
                for i in ls:
                    w[i, p].Start = 1.0

        t0 = time.perf_counter()
        m.optimize()
        rt = time.perf_counter() - t0
        if m.SolCount == 0:
            return {"ok": False, "message": f"시간 제한 안에 해를 찾지 못했습니다 (status {m.Status})."}
        visits = collections.defaultdict(list)
        for (i, p), v in w.items():
            if v.X > 0.5:
                visits[p, inst.lines[i][1]].append(i)
        assign = {}
        for (k, r), v in z.items():
            if v.X > 0.5 and k in visits:
                assign[k] = r
        ev = evaluate(inst, dict(visits), assign)
        ev.update({"ok": True, "visits": dict(visits), "assign": assign, "time_ms": 1000 * rt,
                   "optimal": m.Status == GRB.OPTIMAL, "bound": float(m.ObjBound),
                   "mip_gap": float(m.MIPGap) * 100, "n_vars": m.NumVars, "n_constrs": m.NumConstrs,
                   "message": "최적해" if m.Status == GRB.OPTIMAL else "시간 제한 도달 (현재까지 최선해)"})
        return ev
    except gp.GurobiError as e:
        if is_size_limit_error(e):
            return {"ok": False, "message": f"제한 라이선스 크기 한도({RESTRICTED_LIMIT})를 넘었습니다. 규모를 줄여 주세요."}
        return {"ok": False, "message": f"Gurobi 오류: {e}"}


def run_static(layout, params, n_orders=12, n_robots=4, cand_k=5, seed=0,
               use_gurobi=True, time_limit=30.0, warm_start=True) -> dict:
    inst = make_instance(layout, params, n_orders, n_robots, cand_k, seed)
    rows, best = [], None
    for pk, (plabel, _) in STATIC_POD.items():
        for rk, (rlabel, _) in STATIC_ROBOT.items():
            ev = run_heuristic(inst, pk, rk)
            ev["method"] = f"{plabel} + {rlabel}"
            ev["kind"] = "휴리스틱"
            ev["pod_key"], ev["robot_key"] = pk, rk
            rows.append(ev)
            if best is None or ev["makespan"] < best["makespan"]:
                best = ev
    milp = None
    if use_gurobi:
        milp = solve_milp(inst, time_limit, warm_start=best if warm_start else None)
        if milp.get("ok"):
            milp["method"] = "Gurobi MILP" + (" (휴리스틱 warm start)" if warm_start else "")
            milp["kind"] = "솔버"
    return {"instance": inst, "heuristics": rows, "milp": milp,
            "n_lines": len(inst.lines), "n_orders": inst.n_orders}
