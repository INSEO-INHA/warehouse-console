"""RMFS 이산사건 시뮬레이션 (SimPy).

흐름: 주문 도착 → 대기열(backlog) → [주문 릴리즈] → [주문 → 스테이션 배정]
      → (유휴 AMR 발생/주문 투입 시) 디스패치 = [Pod 선택] → [로봇 배정]
      AMR 운반: 빈차 이동 → Pod 들기 → 적재 이동 → 스테이션 대기([Pod 시퀀싱]) → 피킹
               → ([다중 스테이션 방문]이면 다른 스테이션으로) → 반납 이동([Pod 반납 위치]) → Pod 내려놓기
      모든 이동은 [경로 탐색·충돌 회피] 정책이 정한 경로를 따름.  [ ] = 콘솔에서 고르는 의사결정 정책

단순화 가정 (결과는 절대값보다 '시나리오 간 상대 비교'로 해석하세요)
- 이동은 격자 한 칸씩, 한 칸 시간 = 셀 크기 / AMR 속도. 가감속·회전 시간은 없음
- 경로 정책이 '맨해튼'이면 장애물·다른 AMR을 무시한 맨해튼 경로, 'A*'이면 벽 줄과 (pod를 들었을 때) pod가
  놓인 칸을 피하는 최단 경로(다른 AMR은 무시), '예약 기반'이면 시공간 예약표로 다른 AMR과 같은 칸·맞바꿈을
  피하고 필요하면 기다림. 예약은 움직이는 AMR과 Pod 들기/내리기 중인 칸만 하며, 멈춰 서 있는 AMR(유휴)은
  pod 아래에 있다고 보고 길을 막지 않음. 스테이션 칸은 줄(대기열)로 따로 관리
- 예약 경로를 못 찾으면 잠시 기다렸다 다시 찾고, 그래도 안 되면 교착(데드락)으로 보고 예약을 무시하고 이동(횟수 집계)
- 운반 작업 결정(Pod 선택·로봇 배정)은 일이 생길 때마다(유휴 AMR·새 라인) 내림. 단, Gurobi 정책을 고르고
  재최적화 주기를 0보다 크게 두면 그 주기마다 모아서 한 번에 풀고, 그 사이 유휴 AMR은 다음 주기까지 기다림
- Gurobi 정책은 결정 시점마다 그 순간의 하위 문제를 시간 제한·MIP gap 안에서 풂(하루 전체 최적이 아님)
- 의사결정 계산 시간(휴리스틱·Gurobi)은 시뮬레이션 시계에 반영되지 않음: 계산하는 동안 AMR이 기다리지 않음
- 스테이션마다 작업자 1명이 pod 하나씩 피킹. 스테이션 대기열은 한 줄 통로라 추월이 없어 도착순(FIFO)으로 피킹.
  피킹 순서는 어떤 pod를 먼저 출발시키느냐(Pod 선택·로봇 배정)로 정해짐
- 피킹 시간 = 도착·이탈 처리 + 라인 수 × 라인당 피킹 시간 (라인당 수량은 항상 1개)
- 재고는 모델에 없음: pod에 담긴 SKU는 언제나 꺼낼 수 있다고 가정(재고 소진·보충 없음)
- 배터리·충전은 모델에 없음: AMR은 쉬지 않고 계속 움직일 수 있다고 가정
- 스테이션 대기 버퍼: 스테이션에 배정된 pod(오는 중 + 줄 서서 대기)가 버퍼 길이에 이르면 그 스테이션으로는
  새 pod를 보내지 않음 (피킹 중인 pod 1개는 별도). 버퍼 칸에서의 물리적 막힘은 모델에 없음
- 주문 도착: 포아송 또는 웨이브(정해진 간격마다 묶음 도착). 주문당 라인 수는 기하분포
- 보관 위치는 블록(가로×세로) × 블록 수(행×열)로 만들고, 블록 사이·둘레 통로 폭만큼 거리가 늘어남.
  pod 수 = 보관 위치 수 × (1 − 빈 셀 비율)
- pod가 스테이션에 도착하면 그 스테이션의 미할당 라인 중 pod에 있는 SKU도 함께 피킹(기회 피킹)
- Pod 반납 위치는 출발할 때 예약. 빈 셀 비율이 0이면 반납할 빈 자리가 이동 중인 pod 수만큼뿐이라 반납 정책 효과가 제한적
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass

import numpy as np
import simpy

from ..registry import default_policies, resolve_policy
from .paths import l_path
from .spec import RMFS

ROBOT_STATES = ["빈차 이동", "Pod 들기", "적재 이동", "스테이션 대기", "피킹", "반납 이동", "Pod 내려놓기"]

# 위 설명(docstring)을 화면용으로 나눠 둔 것 (📊 시나리오 비교의 '시뮬레이터 공통 가정'). 가정을 바꾸면 docstring·docs/USER_GUIDE.md와 함께 고칠 것.
# MODEL_FLOW: (단계 이름, 콘솔에서 고르는 의사결정이면 True)
MODEL_FLOW = [("주문 도착", False), ("대기열(backlog)", False), ("주문 릴리즈", True), ("주문 → 스테이션 배정", True),
              ("Pod 선택", True), ("로봇 배정", True), ("빈차 이동", False), ("Pod 들기", False), ("적재 이동", False),
              ("스테이션 대기 · Pod 시퀀싱", True), ("피킹", False), ("다중 스테이션 방문", True), ("반납 이동 · Pod 반납 위치", True),
              ("Pod 내려놓기", False)]
MODEL_FLOW_NOTE = "모든 이동은 '경로 탐색·충돌 회피' 정책이 정한 경로를 따름"
MODEL_ASSUMPTIONS = {
    "이동·경로": [
        "이동은 격자 한 칸씩, 한 칸 시간 = 셀 크기 ÷ AMR 속도. 가감속·회전 시간은 없음",
        "맨해튼: 장애물·다른 AMR을 무시한 경로 / A*: 벽 줄과 (pod를 들었을 때) pod가 놓인 칸을 피하는 최단 경로(다른 AMR은 무시) / "
        "예약 기반: 시공간 예약표로 다른 AMR과 같은 칸·맞바꿈을 피하고 필요하면 기다림",
        "예약은 움직이는 AMR과 Pod 들기/내리기 중인 칸만 함. 멈춰 선(유휴) AMR은 pod 아래에 있다고 보고 길을 막지 않음",
        "예약 경로를 못 찾으면 잠시 기다렸다 다시 찾고, 그래도 안 되면 교착으로 보고 예약을 무시하고 이동(횟수 집계)",
    ],
    "운반 의사결정·Gurobi": [
        "Pod 선택·로봇 배정은 일이 생길 때마다(유휴 AMR·새 라인) 내림",
        "Gurobi 정책에서 재최적화 주기를 0보다 크게 두면 그 주기마다 모아서 풀고, 그 사이 유휴 AMR은 다음 주기까지 기다림",
        "Gurobi는 결정 시점마다 그 순간의 하위 문제를 시간 제한·MIP gap 안에서 풂 (하루 전체 최적이 아님)",
        "의사결정 계산 시간은 시뮬레이션 시계에 반영되지 않음 (AMR이 계산을 기다리지 않음)",
    ],
    "스테이션·피킹": [
        "스테이션마다 작업자 1명이 pod 하나씩 피킹. 대기열은 한 줄 통로라 추월 없이 도착순(FIFO)",
        "피킹 시간 = 도착·이탈 처리 + 라인 수 × 라인당 피킹 시간 (라인당 수량은 항상 1개)",
        "대기 버퍼: 배정된 pod(오는 중 + 대기)가 버퍼 길이에 이르면 그 스테이션으로는 새 pod를 보내지 않음. 버퍼 칸의 물리적 막힘은 없음",
        "pod가 도착하면 그 스테이션의 미할당 라인 중 pod에 있는 SKU도 함께 피킹(기회 피킹)",
    ],
    "재고·배터리": [
        "재고 소진·보충 없음: pod에 담긴 SKU는 언제나 꺼낼 수 있다고 가정",
        "배터리·충전 없음: AMR은 쉬지 않고 계속 움직일 수 있다고 가정",
    ],
    "주문": [
        "주문 도착은 포아송(무작위 간격) 또는 웨이브(정해진 간격마다 묶음 도착)",
        "주문당 라인 수는 1부터 시작하는 기하분포를 최대 라인 수에서 자름",
    ],
    "보관 위치": [
        "보관 위치 = 블록(가로×세로) × 블록 수(행×열). 블록 사이·둘레 통로 폭만큼 거리가 늘어남",
        "pod 수 = 보관 위치 수 × (1 − 빈 셀 비율)",
        "Pod 반납 위치는 출발할 때 예약. 빈 셀 비율이 0이면 반납할 빈 자리가 이동 중인 pod 수만큼뿐이라 반납 정책 효과가 제한적",
    ],
}


@dataclass
class Line:
    id: int
    order: int
    sku: int
    station: int = -1
    claimed: bool = False
    picked: bool = False


@dataclass
class Task:
    pod: int
    station: int
    lines: list


class RMFSSim:
    def __init__(self, layout, orders, params: dict, policies: dict):
        self.L = layout
        self.p = params
        self.orders = sorted(orders, key=lambda o: o.arrival)
        self.policy_names = default_policies(RMFS) | dict(policies)
        self.pol = {k: resolve_policy(RMFS, k, v).func for k, v in self.policy_names.items()
                    if k != "storage_assignment"}
        self.env = simpy.Environment()
        self.S, self.R = len(layout.station_xy), len(layout.robot_xy)
        self.cell, self.v = float(params["cell_size"]), float(params["robot_speed"])
        self.tau = self.cell / self.v                     # 한 칸 이동 시간(초)
        self.T = float(params["sim_minutes"]) * 60.0
        self.W = float(params["warmup_minutes"]) * 60.0
        self.cap = int(params["station_capacity"])
        self.buffer = int(params.get("station_buffer", 10**9))
        # 솔버 설정: Gurobi 정책이 운반 작업 결정에 쓰일 때만 재최적화 주기를 적용
        uses_solver = any(resolve_policy(RMFS, k, self.policy_names[k]).requires_gurobi
                          for k in ("pod_selection", "robot_assignment") if k in self.policy_names)
        self.batch_dt = float(params.get("reopt_interval", 0.0)) if uses_solver else 0.0
        self.solver_stats = {}       # 모델 이름 -> 풀이 횟수·최대 크기·시간·실패

        # 격자: 스테이션이 있는 벽 줄은 스테이션 칸만 드나듦
        self.grid_w, self.grid_h = int(layout.width), int(layout.height)
        self.cell_slot = {(int(x), int(y)): i for i, (x, y) in enumerate(layout.slot_xy)}
        self.queue_cells = {tuple(int(v) for v in c) for c in layout.station_xy}
        self.wall = set()
        for sd in (layout.sides or ["B"]):
            if sd in ("B", "T"):
                y = 0 if sd == "B" else self.grid_h - 1
                self.wall |= {(x, y) for x in range(self.grid_w)}
            else:
                x = 0 if sd == "L" else self.grid_w - 1
                self.wall |= {(x, y) for y in range(self.grid_h)}
        self.wall -= self.queue_cells
        self.resv = {}                 # 예약 기반 경로: {(셀, 시각 칸): 로봇}
        self.n_paths = 0
        self.n_deadlock = 0
        self.path_wait_s = 0.0
        self.move_s = 0.0

        self.pod_slot = layout.pod_slot.astype(int).copy()
        self.pod_home0 = layout.pod_slot.astype(int).copy()
        self.pod_busy = np.zeros(layout.n_pods, dtype=bool)
        self.slot_free = np.ones(layout.n_slots, dtype=bool)
        self.slot_free[self.pod_slot] = False
        self.pod_skus = layout.pod_skus                    # pod별 SKU 집합 (재고는 항상 있다고 가정)
        self.pod_visits = np.zeros(layout.n_pods, dtype=int)
        self.pod_heat = np.array([layout.demand[list(s)].sum() if s else 0.0 for s in layout.pod_skus])
        # 보관 위치별 가장 가까운 스테이션까지 거리(칸) — Pod 배치 변화 추이용
        self.slot_dist = np.abs(layout.slot_xy[:, None, :] - layout.station_xy[None, :, :]).sum(-1).min(1)

        self.robot_xy = layout.robot_xy.astype(int).copy()
        self.robot_idle = [True] * self.R
        self.robot_idle_since = [0.0] * self.R

        self.station_res = [simpy.PriorityResource(self.env, capacity=1) for _ in range(self.S)]
        self.station_open = [0] * self.S
        self.station_pending = [0] * self.S          # 아직 피킹되지 않은 라인 수
        self.unclaimed = [[] for _ in range(self.S)]  # 아직 어떤 pod에도 할당되지 않은 라인 id
        self.inbound = [set() for _ in range(self.S)]  # 이 스테이션으로 오는 중인 pod

        self.lines: list[Line] = []
        self.order_lines: dict[int, list[int]] = {}
        self.order_remaining: dict[int, int] = {}
        self.order_station: dict[int, int] = {}
        self.order_arrival: dict[int, float] = {}
        self.backlog = []            # 릴리즈 전 주문 id (도착 순)
        self.completed = []          # (order_id, arrival, done)
        self.log = []                # (robot, state, start, end) — 간트차트·가동률
        self.segs = []               # (robot, state, start, end, pod, target, lines, 위치점[[t,x,y],...]) — 움직임 재생
        self.cur = [None] * self.R   # 진행 중인 구간 (종료 시각까지 못 끝난 구간을 재생에 넣기 위해)
        self.pod_ev = []             # (시각, pod, slot) slot=-1이면 들어 올림, 아니면 그 위치에 내려놓음
        self.station_log = []        # (station, start, end, n_lines)
        self.travel_m = {"empty": 0.0, "loaded": 0.0}
        self.samples = []
        self.decision_cpu = 0.0
        self.n_decisions = 0
        self.warnings: list[str] = []
        self._warned = set()
        self.warn_counts = collections.Counter()   # 같은 경고가 몇 번 났는지 (화면 표시용)
        self.rr = 0  # round-robin 카운터 (정책에서 사용)

    # ------------------------------------------------------------------ helpers (정책에서 사용)
    def warn(self, msg: str):
        self.warn_counts[msg] += 1
        if msg not in self._warned:
            self._warned.add(msg)
            self.warnings.append(msg)

    @staticmethod
    def dist(a, b) -> float:
        return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))

    def pod_xy(self, p):
        return self.L.slot_xy[self.pod_slot[p]]

    def station_xy(self, s):
        return self.L.station_xy[s]

    def need(self, s) -> dict:
        """스테이션 s의 미할당 라인: {sku: [line ids]}"""
        d = collections.defaultdict(list)
        for lid in self.unclaimed[s]:
            d[self.lines[lid].sku].append(lid)
        return d

    def station_room(self, s) -> int:
        """스테이션 s로 더 보낼 수 있는 pod 수. 배정된 pod(오는 중·대기·피킹 중)가 버퍼 + 1이 되면 0."""
        return max(0, self.buffer + 1 - len(self.inbound[s]))

    def pod_has(self, p, sku) -> bool:
        return sku in self.pod_skus[p]

    def available_pods_with(self, sku):
        """그 SKU를 담고 있고 지금 쓰이지 않는 pod 목록."""
        return [p for p in self.L.sku_pods[sku] if not self.pod_busy[p]]

    def pod_station_dist(self, p, s) -> float:
        return self.dist(self.pod_xy(p), self.station_xy(s))

    def cell_has_pod(self, c) -> bool:
        i = self.cell_slot.get(c)
        return i is not None and not self.slot_free[i]

    def now_step(self) -> int:
        return math.ceil(self.env.now / self.tau - 1e-9)

    def hold_steps(self, cell) -> int:
        """도착한 칸을 예약해 둘 시간 칸 수 (Pod 들기/내리기). 줄 칸은 0."""
        return 0 if tuple(cell) in self.queue_cells else math.ceil(float(self.p["lift_time"]) / self.tau) + 1

    def solver_setup(self, m):
        """Gurobi 모델에 콘솔의 솔버 설정(시간 제한, MIP gap)을 적용."""
        m.Params.TimeLimit = float(self.p.get("solver_time_limit", 2.0))
        m.Params.MIPGap = float(self.p.get("solver_mip_gap", 0.0)) / 100.0

    def solver_record(self, name, m=None, failed=False):
        """풀이 기록: 실제 모델 크기(변수·제약 수)와 풀이 시간을 모음."""
        st = self.solver_stats.setdefault(name, {"풀이 횟수": 0, "최대 변수 수": 0, "최대 제약 수": 0,
                                                 "평균 풀이 시간 (ms)": 0.0, "최대 풀이 시간 (ms)": 0.0,
                                                 "시간 제한 도달": 0, "실패(대체 정책 사용)": 0})
        if failed:
            st["실패(대체 정책 사용)"] += 1
            return
        n = st["풀이 횟수"]
        st["풀이 횟수"] = n + 1
        st["최대 변수 수"] = max(st["최대 변수 수"], int(m.NumVars))
        st["최대 제약 수"] = max(st["최대 제약 수"], int(m.NumConstrs))
        st["평균 풀이 시간 (ms)"] = (st["평균 풀이 시간 (ms)"] * n + 1000.0 * float(m.Runtime)) / (n + 1)
        st["최대 풀이 시간 (ms)"] = max(st["최대 풀이 시간 (ms)"], 1000.0 * float(m.Runtime))
        st["시간 제한 도달"] += int(m.Status == 9)   # GRB.TIME_LIMIT

    def purge_reservations(self):
        k = self.now_step()
        self.resv = {key: r for key, r in self.resv.items() if key[1] >= k}

    # ------------------------------------------------------------------ 주문 흐름
    def _arrivals(self):
        for o in self.orders:
            if o.arrival >= self.T:
                break
            if o.arrival > self.env.now:
                yield self.env.timeout(o.arrival - self.env.now)
            ids = []
            for sku in o.skus:
                lid = len(self.lines)
                self.lines.append(Line(lid, o.id, int(sku)))
                ids.append(lid)
            if not ids:
                continue
            self.order_lines[o.id] = ids
            self.order_remaining[o.id] = len(ids)
            self.order_arrival[o.id] = self.env.now
            self.backlog.append(o.id)
            self._release("arrival")
            self.dispatch()

    def _release(self, trigger):
        """주문 릴리즈 정책이 고른 주문을 대기열에서 꺼내 스테이션에 배정."""
        n_free = sum(max(0, self.cap - n) for n in self.station_open)
        if not self.backlog or n_free == 0:
            return
        ids = self.pol["order_release"](self, trigger, n_free) or []
        inb, seen, pick = set(self.backlog), set(), []
        for oid in ids:
            if oid in inb and oid not in seen:
                seen.add(oid)
                pick.append(oid)
        if len(pick) != len(ids):
            self.warn("주문 릴리즈 정책이 대기열에 없는 주문이나 중복 주문을 골라 제외했습니다.")
        for oid in pick[:n_free]:
            free = [s for s in range(self.S) if self.station_open[s] < self.cap]
            if not free:
                break
            self.backlog.remove(oid)
            s = int(self.pol["order_assignment"](self, oid, free))
            if s not in free:
                self.warn(f"주문 배정 정책이 꽉 찬 스테이션 {s}을(를) 골라 {free[0]}번으로 바꿨습니다.")
                s = free[0]
            self.order_station[oid] = s
            self.station_open[s] += 1
            for lid in self.order_lines[oid]:
                self.lines[lid].station = s
                self.unclaimed[s].append(lid)
                self.station_pending[s] += 1

    def _release_ticker(self):
        every = max(1.0, float(self.p.get("release_interval", 60.0)))
        while True:
            yield self.env.timeout(every)
            self._release("tick")
            self.dispatch()

    # ------------------------------------------------------------------ 디스패치
    def dispatch(self, force=False):
        if self.batch_dt > 0 and not force:     # 재최적화 주기: 주기마다만 결정
            return
        idle = [r for r in range(self.R) if self.robot_idle[r]]
        if not idle or not any(self.unclaimed[s] for s in range(self.S) if self.station_room(s) > 0):
            return
        t0 = time.perf_counter()
        tasks = self.pol["pod_selection"](self, idle, len(idle)) or []
        tasks = self._validate_tasks(tasks)[: len(idle)]
        pairs = self.pol["robot_assignment"](self, idle, tasks) if tasks else []
        self.decision_cpu += time.perf_counter() - t0
        self.n_decisions += 1
        used_r = set()
        for r, task in pairs:
            if r in used_r or not self.robot_idle[r]:
                self.warn("로봇 배정 정책이 같은 로봇을 중복 배정해 일부를 무시했습니다.")
                continue
            used_r.add(r)
            for lid in task.lines:
                self.lines[lid].claimed = True
            claimed = set(task.lines)
            self.unclaimed[task.station] = [l for l in self.unclaimed[task.station] if l not in claimed]
            self.pod_busy[task.pod] = True
            self.inbound[task.station].add(task.pod)
            self.robot_idle[r] = False
            self.env.process(self._trip(r, task))

    def _dispatch_ticker(self):
        while True:
            yield self.env.timeout(self.batch_dt)
            self.dispatch(force=True)

    def _validate_tasks(self, tasks):
        out, pods, seen_lines = [], set(), set()
        room = [self.station_room(s) for s in range(self.S)]
        for t in tasks:
            if t.pod in pods or self.pod_busy[t.pod]:
                continue
            if room[t.station] <= 0:
                self.warn("Pod 선택 정책이 대기 버퍼가 찬 스테이션으로 pod를 보내려 해 해당 작업을 제외했습니다. "
                          "정책에서 sim.station_room(s)를 확인해 주세요.")
                continue
            skus = self.pod_skus[t.pod]
            ok = [l for l in t.lines
                  if l not in seen_lines and not self.lines[l].claimed and not self.lines[l].picked
                  and self.lines[l].station == t.station and self.lines[l].sku in skus]
            if len(ok) != len(t.lines):
                self.warn("Pod 선택 정책이 잘못된 라인(다른 스테이션·pod에 없는 SKU 등)을 포함해 해당 라인을 제외했습니다.")
            if not ok:
                continue
            pods.add(t.pod)
            room[t.station] -= 1
            seen_lines.update(ok)
            out.append(Task(t.pod, t.station, ok))
        return out

    # ------------------------------------------------------------------ 구간 기록
    def _open(self, r, state, pod=-1, tgt=-1, n=0, pts=None, t1=None):
        t0 = self.env.now
        if pts is None:
            pts = [[t0, int(self.robot_xy[r][0]), int(self.robot_xy[r][1])]]
        self.cur[r] = [state, t0, t1, pod, tgt, n, pts]

    def _close(self, r, n=None):
        state, t0, _, pod, tgt, n0, pts = self.cur[r]
        self.cur[r] = None
        t1 = self.env.now
        if t1 <= t0:
            return
        self.log.append((r, state, t0, t1))
        self.segs.append((r, state, t0, t1, pod, tgt, n0 if n is None else n, pts))

    # ------------------------------------------------------------------ 이동
    def _plan(self, r, start, goal, loaded):
        out = self.pol["path_planning"](self, r, start, goal, loaded)
        t_start, path = out if isinstance(out, tuple) else (self.env.now, out)
        path = [tuple(int(v) for v in c) for c in path]
        ok = (path and path[0] == start and path[-1] == goal
              and all(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1 for a, b in zip(path, path[1:])))
        if not ok:
            self.warn("경로 정책이 잘못된 경로(시작·끝 불일치 또는 칸 건너뛰기)를 돌려줘 맨해튼 경로로 대신했습니다.")
            t_start, path = self.env.now, l_path(start, goal)
        self.n_paths += 1
        return max(float(t_start), self.env.now), path

    def _pts(self, now, t_start, path):
        """경로를 꺾이는 점·멈추는 점만 남긴 [시각, x, y] 목록으로 줄임 (재생용)."""
        pts = [[now, *path[0]]]
        if t_start > now:
            pts.append([t_start, *path[0]])
        prev = None
        for i in range(1, len(path)):
            d = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            if prev is not None and d != prev:
                pts.append([t_start + (i - 1) * self.tau, *path[i - 1]])
            prev = d
        if len(path) > 1:
            pts.append([t_start + (len(path) - 1) * self.tau, *path[-1]])
        return pts

    def _move(self, r, target, state, kind, pod=-1, tgt=-1):
        start = (int(self.robot_xy[r][0]), int(self.robot_xy[r][1]))
        goal = (int(target[0]), int(target[1]))
        if start == goal:
            return
        now = self.env.now
        t_start, path = self._plan(r, start, goal, kind == "loaded")
        n_mv = sum(1 for a, b in zip(path, path[1:]) if a != b)
        dur = (t_start - now) + (len(path) - 1) * self.tau
        self._open(r, state, pod, tgt, pts=self._pts(now, t_start, path), t1=now + dur)
        yield self.env.timeout(dur)
        self._close(r)
        self.robot_xy[r] = goal
        self.travel_m[kind] += n_mv * self.cell
        self.move_s += dur
        self.path_wait_s += max(0.0, dur - n_mv * self.tau)

    def _hold(self, r, state, dur, pod=-1, tgt=-1, n=0):
        self._open(r, state, pod, tgt, n, t1=self.env.now + dur)
        yield self.env.timeout(dur)
        self._close(r)

    # ------------------------------------------------------------------ AMR 운반 과정
    def _trip(self, r, task: Task):
        env, p = self.env, task.pod
        slot = int(self.pod_slot[p])
        yield from self._move(r, self.L.slot_xy[slot], "빈차 이동", "empty", p, slot)
        yield from self._hold(r, "Pod 들기", float(self.p["lift_time"]), p, slot)
        self.pod_ev.append((env.now, p, -1))
        self.slot_free[slot] = True
        self.pod_slot[p] = -1

        s, lines, visits = task.station, task.lines, 0
        max_visits = int(self.p.get("max_station_visits", 1))
        while True:
            yield from self._move(r, self.L.station_xy[s], "적재 이동", "loaded", p, s)
            yield from self._visit(r, p, s, lines)
            visits += 1
            nxt = self.pol["multi_station"](self, p, s) if visits < max_visits else None
            if nxt is None:
                break
            nxt = int(nxt)
            skus = self.pod_skus[p]
            lines = [l for l in self.unclaimed[nxt] if self.lines[l].sku in skus] \
                if 0 <= nxt < self.S and nxt != s and self.station_room(nxt) > 0 else []
            if not lines:
                self.warn("다중 스테이션 방문 정책이 들를 수 없는 스테이션(같은 곳·버퍼 꽉 참·처리할 라인 없음)을 골라 바로 반납했습니다.")
                break
            ls = set(lines)
            self.unclaimed[nxt] = [l for l in self.unclaimed[nxt] if l not in ls]
            for l in lines:
                self.lines[l].claimed = True
            self.inbound[nxt].add(p)
            s = nxt

        new_slot = int(self.pol["pod_return"](self, p, s))
        if not (0 <= new_slot < len(self.slot_free)) or not self.slot_free[new_slot]:
            self.warn("반납 정책이 이미 찬 위치를 골라 가장 가까운 빈 위치로 바꿨습니다.")
            free = np.flatnonzero(self.slot_free)
            new_slot = int(free[np.abs(self.L.slot_xy[free] - self.L.station_xy[s]).sum(1).argmin()])
        self.slot_free[new_slot] = False
        yield from self._move(r, self.L.slot_xy[new_slot], "반납 이동", "loaded", p, new_slot)
        self.pod_ev.append((env.now, p, new_slot))
        yield from self._hold(r, "Pod 내려놓기", float(self.p["lift_time"]), p, new_slot)
        self.pod_slot[p] = new_slot
        self.pod_busy[p] = False
        self.robot_idle[r] = True
        self.robot_idle_since[r] = env.now
        self.dispatch()

    def _visit(self, r, p, s, lines):
        """스테이션 s에서 줄 서고(시퀀싱 정책 순서) 피킹. 배정 라인 먼저, 그다음 기회 피킹."""
        env = self.env
        self._open(r, "스테이션 대기", p, s)
        prio = float(self.pol["pod_sequencing"](self, p, s, lines))
        with self.station_res[s].request(priority=prio) as req:
            yield req
            self._close(r)
            skus = self.pod_skus[p]
            take, keep = list(lines), []
            for l in self.unclaimed[s]:
                if self.lines[l].sku in skus:
                    take.append(l)
                    self.lines[l].claimed = True
                else:
                    keep.append(l)
            self.unclaimed[s] = keep
            t = env.now
            dur = self.p["handling_time"] + self.p["pick_time"] * len(take)
            yield from self._hold(r, "피킹", dur, p, s, len(take))
            self.station_log.append((s, t, env.now, len(take)))
            self.pod_visits[p] += 1
            done_any = False
            for l in take:
                ln = self.lines[l]
                ln.picked = True
                self.station_pending[s] -= 1
                self.order_remaining[ln.order] -= 1
                if self.order_remaining[ln.order] == 0:
                    self.completed.append((ln.order, self.order_arrival[ln.order], env.now))
                    self.station_open[s] -= 1
                    done_any = True
        self.inbound[s].discard(p)
        if done_any:
            self._release("completion")
        self.dispatch()

    def _pod_dist(self):
        """보관 중인 pod(운반 중 제외)의 가장 가까운 스테이션까지 평균 거리: 단순 평균, 회전율 가중 평균."""
        on = self.pod_slot >= 0
        d = self.slot_dist[self.pod_slot[on]]
        w = self.pod_heat[on]
        return {"Pod 평균 거리(칸)": float(d.mean()) if len(d) else float("nan"),
                "회전율 가중 Pod 평균 거리(칸)": float((d * w).sum() / w.sum()) if w.sum() > 0 else float("nan")}

    def _sampler(self, every=60.0):
        while True:
            self.samples.append({
                "t_min": self.env.now / 60.0,
                "대기 주문(backlog)": len(self.backlog),
                "스테이션에 열린 주문": sum(self.station_open),
                "유휴 AMR": sum(self.robot_idle),
                "누적 완료 주문": len(self.completed),
                **self._pod_dist(),
            })
            yield self.env.timeout(every)

    # ------------------------------------------------------------------ 실행·결과
    def run(self) -> dict:
        wall0 = time.perf_counter()
        if self.policy_names.get("pod_return") != "home" and float(self.p.get("empty_ratio", 1.0)) <= 0.0:
            self.warn("빈 셀 비율이 0이라, 반납할 수 있는 빈 자리가 이동 중인 pod 수(대략 AMR 수)만큼뿐입니다. "
                      "Pod 반납 위치 정책의 효과가 제한적입니다.")
        self.env.process(self._arrivals())
        self.env.process(self._sampler())
        self.env.process(self._release_ticker())
        if self.batch_dt > 0:
            self.env.process(self._dispatch_ticker())
        self.env.run(until=self.T)
        return self._results(time.perf_counter() - wall0)

    def _clip(self, a, b):
        return max(0.0, min(b, self.T) - max(a, self.W))

    def _results(self, wall) -> dict:
        win = self.T - self.W
        hours = win / 3600.0
        done = [(o, a, d) for o, a, d in self.completed if self.W <= d <= self.T]
        cyc = np.array([d - a for _, a, d in done]) if done else np.array([np.nan])
        busy_r = np.zeros(self.R)
        for r, st, a, b in self.log:
            busy_r[r] += self._clip(a, b)
        busy_s = np.zeros(self.S)
        lines_w, visits_w = 0, 0
        for s, a, b, n in self.station_log:
            busy_s[s] += self._clip(a, b)
            if self.W <= b <= self.T:
                lines_w += n
                visits_w += 1
        state_time = collections.Counter()
        for _, st, a, b in self.log:
            state_time[st] += self._clip(a, b)
        tot = self.R * win
        state_share = {st: state_time.get(st, 0.0) / tot for st in ROBOT_STATES}
        state_share["유휴"] = max(0.0, 1.0 - sum(state_share.values()))
        n_arrived = len(self.order_arrival)
        late = sum(1 for o in self.orders if o.arrival >= self.T)
        if late:
            self.warn(f"시뮬레이션 종료 이후에 도착하는 주문 {late}건은 반영되지 않았습니다. 시뮬레이션 시간을 늘려 보세요.")
        if not done:
            self.warn("워밍업 이후에 완료된 주문이 없어 처리량·사이클 타임을 계산할 수 없습니다. "
                      "워밍업을 줄이거나 시뮬레이션 시간을 늘려 보세요.")
        if self.n_deadlock:
            self.warn(f"예약 기반 경로에서 길을 찾지 못한 경우(교착 의심)가 {self.n_deadlock}번 있어, "
                      "그때는 예약을 무시하고 이동했습니다.")
        kpi = {
            "처리량 (주문/시간)": len(done) / hours,
            "처리량 (라인/시간)": lines_w / hours,
            "평균 주문 사이클 타임 (분)": float(cyc.mean()) / 60.0 if done else float("nan"),
            "P95 주문 사이클 타임 (분)": float(np.nanpercentile(cyc, 95)) / 60.0 if done else float("nan"),
            "Pod 방문당 피킹 라인 수": lines_w / visits_w if visits_w else float("nan"),
            "AMR 평균 가동률 (%)": 100.0 * busy_r.mean() / win,
            "스테이션 평균 가동률 (%)": 100.0 * busy_s.mean() / win,
            "AMR 1대당 주행거리 (m/시간)": (self.travel_m["empty"] + self.travel_m["loaded"]) / self.R / (self.T / 3600.0),
            "빈차 주행 비율 (%)": 100.0 * self.travel_m["empty"] / max(1e-9, self.travel_m["empty"] + self.travel_m["loaded"]),
            "이동 중 길 비키기 대기 비율 (%)": 100.0 * self.path_wait_s / max(1e-9, self.move_s),
            "교착 해소(예약 무시) 횟수": self.n_deadlock,
            "종료 시 대기 주문 수": len(self.backlog),
            "종료 시 미완료 주문 수": n_arrived - len(self.completed),
            "도착 주문 수": n_arrived,
            "의사결정 평균 계산시간 (ms)": 1000.0 * self.decision_cpu / max(1, self.n_decisions),
            "의사결정 횟수": self.n_decisions,
        }
        # 종료 시각까지 끝나지 않은 구간도 재생에 넣음 (끝 시각을 모르면 종료 시각까지)
        open_segs = [(r, st, t0, t1 if t1 is not None else self.T, pod, tgt, n, pts)
                     for r, c in enumerate(self.cur) if c is not None
                     for st, t0, t1, pod, tgt, n, pts in [c]]
        return {
            "kpi": kpi,
            "robot_util": (100.0 * busy_r / win).tolist(),
            "station_util": (100.0 * busy_s / win).tolist(),
            "state_share": state_share,
            "samples": self.samples,
            "gantt": self.log,
            "cycle_times_min": (cyc / 60.0).tolist() if done else [],
            "completions": [d for _, _, d in self.completed],
            "warnings": self.warnings,
            "warning_counts": dict(self.warn_counts),
            "policies": self.policy_names,
            "wall_time_s": wall,
            "final_pod_slot": self.pod_slot.copy(),
            "segs": self.segs + open_segs,
            "pod_ev": self.pod_ev,
            "arrivals": sorted(self.order_arrival.values()),
            "solver_stats": [{"모델": k, **v} for k, v in self.solver_stats.items()],
        }
