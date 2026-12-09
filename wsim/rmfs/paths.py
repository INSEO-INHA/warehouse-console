"""경로 탐색 도구: 맨해튼 경로, 격자 A*, 예약 기반(시공간) A*.

경로 = 한 칸 이동(또는 제자리 대기)마다 한 원소인 셀 목록. 한 칸에 걸리는 시간은 sim.tau(= 셀 크기 / 속도).
같은 셀이 연달아 나오면 그 시간 동안 제자리에서 기다린다는 뜻입니다.

격자 규칙 (A*, 예약 기반)
- 스테이션이 있는 벽 줄은 통로가 아님 (스테이션 칸만 드나듦)
- 빈 AMR은 pod 아래를 지나갈 수 있고, pod를 든 AMR은 pod가 놓인 칸을 지나가지 않음
  (길이 전혀 없을 때만 큰 벌점을 주고 통과 — 블록 폭이 3 이상이면 생길 수 있음)
"""
from __future__ import annotations

import heapq
import math

STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))
LOADED_PENALTY = 50        # pod를 든 채 pod 아래를 지날 때 벌점(칸 수 환산)
MAX_EXPAND = 20000         # 탐색 한도 (넘으면 실패로 보고 대기 후 재시도)


def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def l_path(a, b) -> list:
    """가로 먼저, 다음 세로로 가는 맨해튼 경로 (장애물 무시)."""
    out = [tuple(a)]
    x, y = a
    while x != b[0]:
        x += 1 if b[0] > x else -1
        out.append((x, y))
    while y != b[1]:
        y += 1 if b[1] > y else -1
        out.append((x, y))
    return out


def _step_cost(sim, c, loaded, start, goal):
    if loaded and c != start and c != goal and sim.cell_has_pod(c):
        return 1 + LOADED_PENALTY
    return 1


def _neighbors(sim, c):
    for dx, dy in STEPS:
        n = (c[0] + dx, c[1] + dy)
        if 0 <= n[0] < sim.grid_w and 0 <= n[1] < sim.grid_h and n not in sim.wall:
            yield n


def astar(sim, start, goal, loaded) -> list:
    """시간을 고려하지 않는 격자 A* 최단 경로. 길이 없으면 맨해튼 경로."""
    start, goal = tuple(start), tuple(goal)
    if start == goal:
        return [start]
    g = {start: 0}
    prev = {}
    heap = [(manhattan(start, goal), 0, start)]
    while heap:
        _, gc, c = heapq.heappop(heap)
        if c == goal:
            path = [c]
            while c in prev:
                c = prev[c]
                path.append(c)
            return path[::-1]
        if gc > g.get(c, math.inf):
            continue
        for n in _neighbors(sim, c):
            ng = gc + _step_cost(sim, n, loaded, start, goal)
            if ng < g.get(n, math.inf):
                g[n], prev[n] = ng, c
                heapq.heappush(heap, (ng + manhattan(n, goal), ng, n))
    return l_path(start, goal)


def path_uses_pod_cells(sim, path, loaded) -> bool:
    return loaded and any(sim.cell_has_pod(c) for c in path[1:-1])


# ---------------------------------------------------------------- 예약 기반 (Cooperative A*)
def _free(sim, r, c, k):
    if c in sim.queue_cells:   # 스테이션 칸은 줄(대기열)로 따로 관리
        return True
    o = sim.resv.get((c, k))
    return o is None or o == r


def _swap_ok(sim, r, a, b, k):
    """a→b 이동(k → k+1)이 다른 AMR의 b→a 이동과 맞바뀌지 않는지."""
    o = sim.resv.get((b, k))
    return o is None or o == r or sim.resv.get((a, k + 1)) != o


def timed_astar(sim, r, start, goal, loaded, k0, hold):
    """시공간 A*: (셀, 시각 칸) 상태로 다른 AMR의 예약을 피하는 경로. 도착 후 hold칸 동안 목표 칸이 비어 있어야 함."""
    start, goal = tuple(start), tuple(goal)
    horizon = k0 + 3 * manhattan(start, goal) + 80
    h0 = manhattan(start, goal)
    heap = [(h0, 0, k0, start)]
    prev, best = {}, {(start, k0): 0}
    seen = set()
    n_exp = 0
    while heap:
        _, gc, k, c = heapq.heappop(heap)
        if (c, k) in seen:
            continue
        seen.add((c, k))
        if c == goal and all(_free(sim, r, goal, k + i) for i in range(1, hold + 1)):
            path = [c]
            key = (c, k)
            while key in prev:
                key = prev[key]
                path.append(key[0])
            return path[::-1]
        n_exp += 1
        if n_exp > MAX_EXPAND or k >= horizon:
            continue
        for n in [c, *_neighbors(sim, c)]:
            if (n, k + 1) in seen or not _free(sim, r, n, k + 1):
                continue
            if n != c and not _swap_ok(sim, r, c, n, k):
                continue
            ng = gc + (_step_cost(sim, n, loaded, start, goal) if n != c else 1)
            if ng < best.get((n, k + 1), math.inf):
                best[(n, k + 1)], prev[(n, k + 1)] = ng, (c, k)
                heapq.heappush(heap, (ng + manhattan(n, goal), ng, k + 1, n))
    return None


def reserve(sim, r, path, k0, hold):
    for i, c in enumerate(path):
        if c not in sim.queue_cells:
            sim.resv[(c, k0 + i)] = r
    last = path[-1]
    if last not in sim.queue_cells:
        for i in range(1, hold + 1):
            sim.resv[(last, k0 + len(path) - 1 + i)] = r
