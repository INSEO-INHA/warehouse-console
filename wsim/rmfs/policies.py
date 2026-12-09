"""RMFS 의사결정 정책 모음 (휴리스틱 + Gurobi).

함수 시그니처
- storage_assignment: f(rng, n_pods, cap, copies, demand, pod_dist) -> list[set]  (pod별 SKU 집합)
- order_release:      f(sim, trigger, n_free) -> list[order_id]   대기열(sim.backlog)에서 지금 꺼낼 주문, 최대 n_free개
                      trigger: "arrival"(주문 도착) / "completion"(주문 완료) / "tick"(릴리즈 간격마다)
- order_assignment:   f(sim, order_id, free_stations) -> station
- pod_selection:      f(sim, idle_robots, max_tasks) -> list[Task]
- robot_assignment:   f(sim, idle_robots, tasks) -> list[(robot, Task)]
- path_planning:      f(sim, robot, start, goal, loaded) -> 셀 목록 또는 (출발 시각, 셀 목록)
                      셀 목록은 한 칸(sim.tau초)마다 한 원소, 같은 셀 반복 = 제자리 대기. 처음 = start, 끝 = goal
- pod_sequencing:     f(sim, pod, station, lines) -> 우선순위 숫자 (작을수록 먼저 피킹). 기본은 도착순(추월 없는 한 줄 대기열)
- multi_station:      f(sim, pod, station) -> 다음에 들를 스테이션 또는 None(반납)
- pod_return:         f(sim, pod, station) -> slot index

`sim`(RMFSSim)이 제공하는 도우미: sim.need(s), sim.available_pods_with(sku), sim.pod_station_dist(p, s),
sim.pod_xy(p), sim.station_xy(s), sim.robot_xy[r], sim.dist(a, b), sim.L(레이아웃), sim.warn(msg),
sim.station_room(s) (스테이션 대기 버퍼에 남은 자리 — pod_selection은 0인 스테이션으로 pod를 보내면 안 됨),
sim.pod_has(p, sku), sim.pod_skus[p], sim.backlog, sim.order_lines[oid],
sim.order_arrival[oid], sim.env.now, sim.p(파라미터). 경로 도구는 wsim/rmfs/paths.py
"""
from __future__ import annotations

import collections

import numpy as np

from ..registry import register_policy
from ..solver import gurobi_ok, is_size_limit_error, new_model
from . import paths
from .layout import fill_pods
from .sim import Task

W = "RMFS"
POD_TOP_K = 20   # Gurobi 최적 커버: 스테이션별 후보 pod 수


def solver_size_estimate(params, policies, layout) -> list[dict]:
    """고른 Gurobi 정책의 결정 시점 모델 크기(변수·제약 수) 추정. 실행 전 화면 표시용.

    보통 = 스테이션마다 주문 슬롯이 꽉 차 있고 라인마다 그 SKU를 담은 pod 수(평균 복제 수)만큼 후보가 있을 때,
    최대 = 후보 pod가 모두 스테이션의 모든 라인을 덮는다고 볼 때 / 모든 AMR이 한꺼번에 유휴일 때.
    """
    S, R = int(params["n_stations"]), int(params["n_robots"])
    L_s = int(round(params["station_capacity"] * params["mean_lines"]))      # 스테이션당 대기 라인 수
    rows = []
    if policies.get("pod_selection") == "gurobi_cover":
        copies = layout.n_pods * params["bins_per_pod"] / max(1, params["n_skus"])   # SKU당 평균 보관 pod 수
        C_max = S * POD_TOP_K
        w_max = min(C_max * min(params["bins_per_pod"], L_s), S * L_s * POD_TOP_K)
        w_typ = int(round(S * L_s * min(POD_TOP_K, copies)))
        C_typ = min(C_max, w_typ)
        rows.append({"모델": "Pod 선택 (최적 커버)",
                     "변수 수 (보통)": C_typ + w_typ, "변수 수 (최대)": C_max + w_max,
                     "제약 수 (보통)": w_typ + S * L_s + C_typ + 1 + S,
                     "제약 수 (최대)": w_max + S * L_s + C_max + 1 + S})
    if policies.get("robot_assignment") == "gurobi_assign":
        T = min(R, S * (int(params["station_buffer"]) + 1))           # 한 번에 만들 수 있는 운반 작업 수
        idle_typ = max(1, R // 4)
        rows.append({"모델": "로봇 배정 (할당)",
                     "변수 수 (보통)": idle_typ * min(idle_typ, T), "변수 수 (최대)": R * T,
                     "제약 수 (보통)": idle_typ + min(idle_typ, T) + 1, "제약 수 (최대)": R + T + 1})
    return rows


# =========================================================== SKU 보관 배치
@register_policy(W, "storage_assignment", "random", "무작위 배치",
                 "SKU 복제본을 pod 전체에 고르게, 무작위로 흩어 넣습니다. 비교의 기준점으로 쓰기 좋습니다.", default=True)
def storage_random(rng, n_pods, cap, copies, demand, pod_dist):
    items = np.repeat(np.arange(len(copies)), copies)
    rng.shuffle(items)
    return fill_pods(items, rng.permutation(n_pods), n_pods, cap, sequential=False)


@register_policy(W, "storage_assignment", "class_based", "ABC(회전율) 기반 배치",
                 "수요가 많은 SKU일수록 스테이션에 가까운 pod에 넣습니다. "
                 "빈 여유가 적어 복제가 거의 없을 때 효과가 크고, 복제가 많으면 오히려 불리할 수 있습니다(실험해 볼 거리).")
def storage_class(rng, n_pods, cap, copies, demand, pod_dist):
    order = np.argsort(-demand, kind="stable")
    items = np.repeat(order, copies[order])
    return fill_pods(items, np.argsort(pod_dist, kind="stable"), n_pods, cap, sequential=True)


# =========================================================== 주문 릴리즈
@register_policy(W, "order_release", "immediate", "즉시 (선착순)",
                 "스테이션에 자리가 나는 즉시, 먼저 온 주문부터 꺼냅니다.", default=True)
def release_immediate(sim, trigger, n_free):
    return sim.backlog[:n_free]


@register_policy(W, "order_release", "periodic", "일정 주기 묶음",
                 "'주문 릴리즈 간격(초)'마다 그동안 쌓인 주문을 한꺼번에(자리만큼) 꺼냅니다. "
                 "묶어서 넘기면 같은 pod로 여러 주문을 처리할 기회가 늘지만 주문이 기다리는 시간도 늘어납니다.")
def release_periodic(sim, trigger, n_free):
    return sim.backlog[:n_free] if trigger == "tick" else []


@register_policy(W, "order_release", "fewest_lines", "라인 적은 주문 먼저 (SPT)",
                 "자리가 나면 라인 수가 적은 주문부터 꺼냅니다(같으면 먼저 온 순). "
                 "평균 사이클 타임은 줄지만 큰 주문이 오래 기다릴 수 있습니다.")
def release_spt(sim, trigger, n_free):
    return sorted(sim.backlog, key=lambda o: (len(sim.order_lines[o]), sim.order_arrival[o]))[:n_free]


# =========================================================== 주문 → 스테이션 배정
@register_policy(W, "order_assignment", "round_robin", "순환(Round-robin)",
                 "빈 슬롯이 있는 스테이션을 차례대로 돌아가며 배정합니다.")
def order_rr(sim, oid, free):
    S = sim.S
    for k in range(S):
        s = (sim.rr + k) % S
        if s in free:
            sim.rr = s + 1
            return s
    return free[0]


@register_policy(W, "order_assignment", "shortest_queue", "최소 작업량",
                 "남은 피킹 라인이 가장 적은 스테이션에 배정합니다.", default=True)
def order_sq(sim, oid, free):
    return min(free, key=lambda s: (sim.station_pending[s], s))


@register_policy(W, "order_assignment", "sku_affinity", "SKU 연관성",
                 "이미 그 스테이션으로 오는 pod나 대기 라인과 SKU가 많이 겹치는 스테이션에 배정해 pod 재사용을 늘립니다. "
                 "연관 SKU가 없거나 겹치는 수가 같으면 작업량(남은 피킹 라인)이 가장 적은 스테이션에 배정합니다.")
def order_affinity(sim, oid, free):
    skus = {sim.lines[l].sku for l in sim.order_lines[oid]}

    def score(s):
        hit = sum(1 for k in skus if any(k in sim.L.pod_skus[p] for p in sim.inbound[s]))
        hit += len(skus & {sim.lines[l].sku for l in sim.unclaimed[s]})
        return (-hit, sim.station_pending[s], s)
    return min(free, key=score)


# =========================================================== Pod 선택
def _pending_lines_in_order(sim):
    lids = [l for s in range(sim.S) for l in sim.unclaimed[s]]
    return sorted(lids)  # line id = 도착 순서


@register_policy(W, "pod_selection", "fcfs_nearest", "선착순 + 최근접 Pod",
                 "가장 오래된 라인부터, 그 SKU가 있는 가장 가까운 pod를 고릅니다. 그 pod가 함께 커버하는 같은 스테이션 라인도 같이 처리합니다.")
def pod_fcfs_nearest(sim, idle, max_tasks):
    tasks, used, taken = [], set(), set()
    room = [sim.station_room(s) for s in range(sim.S)]
    for lid in _pending_lines_in_order(sim):
        if len(tasks) >= max_tasks:
            break
        if lid in taken or room[sim.lines[lid].station] <= 0:
            continue
        ln = sim.lines[lid]
        cands = [p for p in sim.available_pods_with(ln.sku) if p not in used]
        if not cands:
            continue
        p = min(cands, key=lambda q: sim.pod_station_dist(q, ln.station))
        skus = sim.L.pod_skus[p]
        cover = [l for l in sim.unclaimed[ln.station] if l not in taken and sim.lines[l].sku in skus]
        tasks.append(Task(p, ln.station, cover))
        room[ln.station] -= 1
        used.add(p)
        taken.update(cover)
    return tasks


def _cover_table(sim, need_by_station, used):
    cover = {}
    for s, need in need_by_station.items():
        for sku, lids in need.items():
            for p in sim.available_pods_with(sku):
                if p in used:
                    continue
                cover.setdefault((p, s), []).extend(lids)
    return cover


@register_policy(W, "pod_selection", "max_cover", "최대 커버 (Greedy)",
                 "대기 라인을 가장 많이 한 번에 처리할 수 있는 pod부터 고릅니다(동점이면 가까운 pod).", default=True)
def pod_max_cover(sim, idle, max_tasks):
    room = [sim.station_room(s) for s in range(sim.S)]
    need = {s: sim.need(s) for s in range(sim.S) if sim.unclaimed[s] and room[s] > 0}
    tasks, used = [], set()
    while need and len(tasks) < max_tasks:
        cover = _cover_table(sim, need, used)
        if not cover:
            break
        (p, s), lids = max(cover.items(), key=lambda kv: (len(kv[1]), -sim.pod_station_dist(*kv[0])))
        tasks.append(Task(p, s, list(lids)))
        used.add(p)
        room[s] -= 1
        for sku in sim.L.pod_skus[p]:
            need[s].pop(sku, None)
        if not need[s] or room[s] <= 0:
            del need[s]
    return tasks


@register_policy(W, "pod_selection", "gurobi_cover", "Gurobi 최적 커버 (MILP)",
                 "이번 결정 시점에서 '처리 라인 수 − 이동거리 패널티'를 최대화하는 pod·스테이션 조합을 MILP로 풉니다. "
                 "스테이션별 후보 pod는 커버 상위 20개로 제한. 시간 제한·MIP gap은 '솔버 설정'.", requires_gurobi=True)
def pod_gurobi_cover(sim, idle, max_tasks, top_k=POD_TOP_K, dist_weight=0.5):
    if not gurobi_ok():
        sim.warn("Gurobi를 쓸 수 없어 Pod 선택을 '최대 커버 (Greedy)'로 대신했습니다.")
        return pod_max_cover(sim, idle, max_tasks)
    try:
        import gurobipy as gp
        from gurobipy import GRB
        room = [sim.station_room(s) for s in range(sim.S)]
        need = {s: sim.need(s) for s in range(sim.S) if sim.unclaimed[s] and room[s] > 0}
        cand = {}
        for s, nd in need.items():
            cov = collections.defaultdict(list)
            for sku, lids in nd.items():
                for p in sim.available_pods_with(sku):
                    cov[p].extend(lids)
            ranked = sorted(cov.items(), key=lambda kv: (-len(kv[1]), sim.pod_station_dist(kv[0], s)))[:top_k]
            for p, lids in ranked:
                cand[(p, s)] = lids
        if not cand:
            return []
        dmax = max(sim.pod_station_dist(p, s) for p, s in cand) + 1.0
        m = new_model("pod_cover")
        sim.solver_setup(m)
        y = {c: m.addVar(vtype=GRB.BINARY) for c in cand}
        w = {}
        by_line = collections.defaultdict(list)
        by_pod = collections.defaultdict(list)
        for c, lids in cand.items():
            by_pod[c[0]].append(y[c])
            for l in lids:
                w[l, c] = m.addVar(vtype=GRB.BINARY)
                by_line[l].append(w[l, c])
                m.addConstr(w[l, c] <= y[c])
        for vs in by_line.values():
            m.addConstr(gp.quicksum(vs) <= 1)
        for vs in by_pod.values():
            if len(vs) > 1:
                m.addConstr(gp.quicksum(vs) <= 1)
        m.addConstr(gp.quicksum(y.values()) <= max_tasks)
        for s in need:  # 스테이션 대기 버퍼
            m.addConstr(gp.quicksum(y[c] for c in cand if c[1] == s) <= room[s])
        m.setObjective(gp.quicksum(w.values())
                       - dist_weight * gp.quicksum(sim.pod_station_dist(*c) / dmax * y[c] for c in cand),
                       GRB.MAXIMIZE)
        m.optimize()
        sim.solver_record("Pod 선택 (최적 커버)", m)
        if m.SolCount == 0:
            raise RuntimeError("해를 찾지 못함")
        tasks = []
        for c in cand:
            if y[c].X > 0.5:
                lids = [l for l in cand[c] if w[l, c].X > 0.5]
                if lids:
                    tasks.append(Task(c[0], c[1], lids))
        return tasks
    except Exception as e:
        reason = "제한 라이선스 크기 초과" if is_size_limit_error(e) else str(e)
        sim.solver_record("Pod 선택 (최적 커버)", failed=True)
        sim.warn(f"Gurobi Pod 선택 실패({reason}) → 해당 시점은 '최대 커버 (Greedy)'로 대신했습니다.")
        return pod_max_cover(sim, idle, max_tasks)


# =========================================================== 로봇 배정
def _cost(sim, r, task):
    return sim.dist(sim.robot_xy[r], sim.pod_xy(task.pod))


@register_policy(W, "robot_assignment", "fcfs", "선착순(가장 오래 쉰 로봇)",
                 "가장 오래 유휴 상태였던 로봇부터 작업 순서대로 배정합니다.")
def robot_fcfs(sim, idle, tasks):
    order = sorted(idle, key=lambda r: sim.robot_idle_since[r])
    return list(zip(order, tasks))


@register_policy(W, "robot_assignment", "nearest", "최근접 로봇 (Greedy)",
                 "작업마다 그 pod에 가장 가까운 유휴 로봇을 배정합니다.", default=True)
def robot_nearest(sim, idle, tasks):
    free, out = list(idle), []
    for t in tasks:
        if not free:
            break
        r = min(free, key=lambda q: _cost(sim, q, t))
        free.remove(r)
        out.append((r, t))
    return out


@register_policy(W, "robot_assignment", "hungarian", "헝가리안 (최소 총거리)",
                 "유휴 로봇과 작업 사이의 총 빈차 이동거리를 최소화하는 1:1 매칭(헝가리안 알고리즘).")
def robot_hungarian(sim, idle, tasks):
    from scipy.optimize import linear_sum_assignment
    if not tasks:
        return []
    C = np.array([[_cost(sim, r, t) for t in tasks] for r in idle])
    ri, ti = linear_sum_assignment(C)
    return [(idle[i], tasks[j]) for i, j in zip(ri, ti)]


@register_policy(W, "robot_assignment", "gurobi_assign", "Gurobi 할당 (MILP)",
                 "데모용: 헝가리안과 같은 문제를 솔버로 풀어 연동 구조를 보여줌. "
                 "같은 문제라 KPI는 헝가리안과 거의 같게 나옵니다(같은 비용의 해가 여럿이면 고르는 해가 다를 수 있음).",
                 requires_gurobi=True, demo=True)
def robot_gurobi(sim, idle, tasks):
    if not gurobi_ok():
        sim.warn("Gurobi를 쓸 수 없어 로봇 배정을 '헝가리안'으로 대신했습니다.")
        return robot_hungarian(sim, idle, tasks)
    if not tasks:
        return []
    try:
        import gurobipy as gp
        from gurobipy import GRB
        m = new_model("robot_assign")
        sim.solver_setup(m)
        x = {(i, j): m.addVar(vtype=GRB.BINARY) for i in range(len(idle)) for j in range(len(tasks))}
        for i in range(len(idle)):
            m.addConstr(gp.quicksum(x[i, j] for j in range(len(tasks))) <= 1)
        for j in range(len(tasks)):
            m.addConstr(gp.quicksum(x[i, j] for i in range(len(idle))) <= 1)
        m.addConstr(gp.quicksum(x.values()) == min(len(idle), len(tasks)))
        m.setObjective(gp.quicksum(_cost(sim, idle[i], tasks[j]) * v for (i, j), v in x.items()), GRB.MINIMIZE)
        m.optimize()
        sim.solver_record("로봇 배정 (할당)", m)
        return [(idle[i], tasks[j]) for (i, j), v in x.items() if v.X > 0.5]
    except Exception as e:
        reason = "제한 라이선스 크기 초과" if is_size_limit_error(e) else str(e)
        sim.solver_record("로봇 배정 (할당)", failed=True)
        sim.warn(f"Gurobi 로봇 배정 실패({reason}) → '헝가리안'으로 대신했습니다.")
        return robot_hungarian(sim, idle, tasks)


# =========================================================== 경로 탐색·충돌 회피
@register_policy(W, "path_planning", "manhattan", "맨해튼 (충돌 무시)",
                 "가로 먼저, 다음 세로로 곧장 갑니다. 벽·pod·다른 AMR을 모두 무시하는 가장 단순한 기준선으로, "
                 "Pod를 든 AMR도 pod 아래를 지나갑니다(빈 AMR과 구분하지 않음).", default=True)
def path_manhattan(sim, r, start, goal, loaded):
    return paths.l_path(start, goal)


@register_policy(W, "path_planning", "astar", "A* 최단 경로 (충돌 무시)",
                 "격자 A*로 최단 경로를 찾습니다. Pod를 든 AMR은 통로만 이동하고, 빈 AMR은 pod 아래를 지나갈 수 있습니다. "
                 "다른 AMR과의 충돌은 무시합니다. 블록 가로가 3칸 이상이면 가운데 열 pod는 통로에 닿지 않아, 그 pod만 예외로 pod 아래를 지나갑니다(경고 표시).")
def path_astar(sim, r, start, goal, loaded):
    path = paths.astar(sim, start, goal, loaded)
    _warn_pod_cells(sim, path, loaded)
    return path


def _warn_pod_cells(sim, path, loaded):
    if paths.path_uses_pod_cells(sim, path, loaded):
        sim.warn("pod를 든 AMR이 통로만으로는 갈 수 없는 위치가 있어 pod 아래를 지나갔습니다(블록 가로가 3칸 이상일 때 생김).")


@register_policy(W, "path_planning", "reservation", "예약 기반 (충돌 회피·교착 처리)",
                 "Cooperative A*: 먼저 움직인 AMR이 칸·시각을 예약하고, 나중 AMR은 예약을 피해 돌아가거나 기다립니다. "
                 "길을 못 찾으면 기다렸다 다시 찾고, 그래도 안 되면 교착으로 보고 예약을 무시합니다(횟수 집계). "
                 "A*와 같은 격자 규칙으로 Pod를 든 AMR은 통로만 이동하고, 빈 AMR은 pod 아래를 지나갈 수 있습니다. "
                 "블록 가로가 3칸 이상이면 가운데 열 pod는 통로에 닿지 않아, 그 pod만 예외로 pod 아래를 지나갑니다(경고 표시). 계산이 가장 무겁습니다.")
def path_reservation(sim, r, start, goal, loaded, retry_waits=(0, 2, 5, 10, 20)):
    if sim.n_paths % 200 == 0:
        sim.purge_reservations()
    k0, hold = sim.now_step(), sim.hold_steps(goal)
    for w in retry_waits:
        path = paths.timed_astar(sim, r, start, goal, loaded, k0 + w, hold)
        if path is not None:
            path = [tuple(start)] * w + path
            paths.reserve(sim, r, path, k0, hold)
            _warn_pod_cells(sim, path, loaded)
            return k0 * sim.tau, path
    sim.n_deadlock += 1
    path = paths.astar(sim, start, goal, loaded)
    _warn_pod_cells(sim, path, loaded)
    return path


# =========================================================== Pod 시퀀싱
# 스테이션 대기열은 한 줄 통로라 뒤 pod가 앞 pod를 추월할 수 없다고 가정 → 도착순만 둠.
# 순서를 바꾸는 규칙을 만들려면 대기열이 아니라 '어떤 pod를 먼저 출발시킬지'(Pod 선택·로봇 배정)에서 조절해야 함.
@register_policy(W, "pod_sequencing", "fifo", "도착순 (FIFO)",
                 "스테이션에 먼저 도착한 pod부터 피킹합니다. 스테이션 대기열은 한 줄로 늘어선 통로라 뒤에 선 pod가 "
                 "앞 pod를 추월할 수 없다고 가정하므로 도착순만 있습니다. 피킹 순서는 어떤 pod를 먼저 출발시키느냐"
                 "(Pod 선택·로봇 배정)로 정해집니다.", default=True)
def seq_fifo(sim, p, s, lines):
    return sim.env.now


# =========================================================== 다중 스테이션 방문
@register_policy(W, "multi_station", "return", "바로 반납",
                 "한 스테이션에서 피킹이 끝나면 곧바로 보관구역에 반납합니다.", default=True)
def multi_return(sim, p, s):
    return None


@register_policy(W, "multi_station", "next_station", "다른 스테이션 경유",
                 "이 pod로 처리할 수 있는 대기 라인이 다른 스테이션에 있고 대기 버퍼에 자리가 있으면, "
                 "라인이 가장 많은(같으면 가까운) 스테이션에 들렀다 반납합니다. 최대 방문 수는 바로 아래 칸에서 정합니다.")
def multi_next(sim, p, s):
    skus = sim.pod_skus[p]
    best = None
    for s2 in range(sim.S):
        if s2 == s or sim.station_room(s2) <= 0:
            continue
        n = sum(1 for l in sim.unclaimed[s2] if sim.lines[l].sku in skus)
        if n:
            key = (-n, sim.dist(sim.station_xy(s), sim.station_xy(s2)))
            if best is None or key < best[0]:
                best = (key, s2)
    return None if best is None else best[1]


# =========================================================== Pod 반납 위치
def _nearest_free(sim, s):
    free = np.flatnonzero(sim.slot_free)
    d = np.abs(sim.L.slot_xy[free] - sim.L.station_xy[s]).sum(1)
    return int(free[d.argmin()])


@register_policy(W, "pod_return", "home", "원래 위치",
                 "pod를 항상 처음 보관 위치로 돌려놓습니다. 그 자리를 다른 pod가 차지했으면 스테이션에서 가장 가까운 빈 위치에 둡니다.",
                 default=True)
def return_home(sim, p, s):
    h = int(sim.pod_home0[p])
    return h if sim.slot_free[h] else _nearest_free(sim, s)


@register_policy(W, "pod_return", "nearest_open", "스테이션에서 가장 가까운 빈 위치",
                 "방금 쓴 pod를 스테이션 근처 빈 위치에 둡니다. 자주 쓰이는 pod가 점점 스테이션 쪽으로 모이는 효과가 있습니다. "
                 "반납 위치는 출발할 때 예약해 두어 두 AMR이 같은 자리로 가지 않습니다. 빈 셀 비율이 0이면 고를 수 있는 빈 자리가 이동 중인 pod 수(대략 AMR 수)만큼뿐이라 효과가 제한적입니다.")
def return_nearest(sim, p, s):
    return _nearest_free(sim, s)


@register_policy(W, "pod_return", "turnover", "회전율 기반",
                 "회전율 높은 pod는 스테이션 가까이, 낮은 pod는 멀리 둡니다. 회전율은 정적 기준으로, pod에 담긴 SKU들의 "
                 "수요(주문 확률) 합입니다(레이아웃 그림의 pod 색과 같은 값, 시뮬레이션 중 호출 횟수로 바뀌지 않음). "
                 "전체 pod 중 회전율 순위(상위 몇 %)와 같은 순위의 거리에 있는 빈 위치를 고르고, 출발할 때 예약합니다. 빈 셀 비율이 0이면 고를 수 있는 빈 자리가 이동 중인 pod 수(대략 AMR 수)만큼뿐이라 효과가 제한적입니다.")
def return_turnover(sim, p, s):
    free = np.flatnonzero(sim.slot_free)
    st = sim.L.station_xy
    d = np.abs(sim.L.slot_xy[free][:, None, :] - st[None, :, :]).sum(-1).min(1)   # 가장 가까운 스테이션까지 거리
    rank = float((sim.pod_heat > sim.pod_heat[p]).mean())                         # 0 = 가장 인기 있는 pod
    order = np.argsort(d, kind="stable")
    return int(free[order[min(len(order) - 1, int(rank * len(order)))]])
