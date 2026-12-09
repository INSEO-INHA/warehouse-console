"""RMFS 레이아웃 생성: 파라미터 → 그리드 위 보관 위치, 스테이션, pod, SKU 배치."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..orders import sku_demand
from ..registry import resolve_policy
from .spec import RMFS

SIDES = {"one": ["B"], "two": ["B", "T"], "four": ["B", "T", "L", "R"]}  # 스테이션을 놓는 벽 (B 아래, T 위, L 왼쪽, R 오른쪽)
SIDE_LABEL = {"B": "아래", "T": "위", "L": "왼쪽", "R": "오른쪽"}
MAX_SLOTS = 20000

# 보관구역 바깥 구역의 깊이: (최소 m, 보관구역 긴 변 대비 비율) 중 큰 값.
# L자 흐름: 왼쪽에서 입고 → 보관구역 → 아래쪽으로 출고. 스테이션이 있는 벽마다 피킹-포장구역이 붙음
ZONE_DEPTH = {"dock": (2.4, 0.05), "receiving": (4.8, 0.14), "pickpack": (6.0, 0.12), "outbound": (3.6, 0.12)}


@dataclass
class Zone:
    key: str
    label: str
    x0: float
    x1: float
    y0: float
    y1: float
    simulated: bool = False  # False면 그림에만 표시(시뮬레이션에는 쓰이지 않음)


def make_zones(width: int, height: int, cell_size: float, sides: list[str]) -> list[Zone]:
    """보관구역 둘레에 입고 도크·입고·반품·피킹-포장(스테이션 벽마다)·출고·출고 도크 구역을 배치."""
    big = max(width, height)
    d = {k: max(2, round(m / cell_size), round(r * big)) for k, (m, r) in ZONE_DEPTH.items()}
    # 보관구역 = 스테이션 줄(맨 바깥 1칸)을 뺀 안쪽
    left = (0.5 if "L" in sides else -0.5)
    right = width - (1.5 if "R" in sides else 0.5)
    bottom = (0.5 if "B" in sides else -0.5)
    top = height - (1.5 if "T" in sides else 0.5)
    zones = [Zone("storage", "보관구역 (AMR · pod)", left, right, bottom, top, simulated=True)]
    pp = d["pickpack"]
    strip = {"B": (left, right, bottom - pp, bottom), "T": (left, right, top, top + pp),
             "L": (left - pp, left, bottom, top), "R": (right, right + pp, bottom, top)}
    for sd in sides:
        label = "피킹-포장구역 (워크스테이션)" if sd == "B" else "피킹-포장"
        zones.append(Zone(f"pickpack_{sd}", label, *strip[sd], simulated=True))
    lx = left - (pp if "L" in sides else 0)       # 입고 쪽 구역이 붙는 왼쪽 끝
    by = bottom - pp                               # 출고 쪽 구역이 붙는 아래쪽 끝 (아래 벽에는 항상 스테이션)
    rx = lx - d["receiving"]
    split = bottom + 0.35 * (top - bottom)         # 입고 65% / 반품 35%
    oy = by - d["outbound"]
    zones += [
        Zone("receiving", "입고구역<br>(검수)", rx, lx, split, top),
        Zone("returns", "반품구역", rx, lx, bottom, split),
        Zone("dock_in", "입고<br>도크", rx - d["dock"], rx, bottom, top),
        Zone("outbound", "출고구역", left, right, oy, by),
        Zone("dock_out", "출고 도크", left, right, oy - d["dock"], oy),
    ]
    return zones


def slot_counts(p: dict) -> tuple[int, int]:
    """(보관 위치 수, pod 수) — 블록 구성과 빈 셀 비율로 정해짐."""
    n_slots = int(p["block_rows"]) * int(p["block_cols"]) * int(p["block_w"]) * int(p["block_h"])
    n_pods = int(round(n_slots * (1.0 - float(p["empty_ratio"]))))
    return n_slots, min(n_slots, n_pods)


@dataclass
class RMFSLayout:
    width: int
    height: int
    slot_xy: np.ndarray      # (n_slots, 2) 보관 위치 좌표(셀)
    station_xy: np.ndarray   # (S, 2)
    pod_slot: np.ndarray     # (n_pods,) 초기 보관 위치 인덱스
    pod_skus: list           # pod별 SKU 집합(frozenset)
    sku_pods: list           # SKU별로 그 SKU가 들어 있는 pod 목록
    demand: np.ndarray       # SKU 수요 확률
    copies: np.ndarray       # SKU별 보관 빈 수(복제 수)
    robot_xy: np.ndarray     # (R, 2) AMR 시작 위치
    params: dict
    zones: list = field(default_factory=list)          # 구역(Zone) 목록, 그림 표시용
    station_side: list = field(default_factory=list)   # 스테이션별 벽 ("B"/"T"/"L"/"R")
    sides: list = field(default_factory=list)          # 스테이션을 놓은 벽 목록 (벽 줄은 통로가 아님)

    @property
    def n_pods(self) -> int:
        return len(self.pod_slot)

    @property
    def n_slots(self) -> int:
        return len(self.slot_xy)

    def summary_help(self) -> dict:
        """요약 항목별 ⓘ 툴팁 (화면 미리보기)."""
        sides = {"B": "아래", "T": "위", "L": "왼쪽", "R": "오른쪽"}
        walls = "·".join(sides[sd] for sd in dict.fromkeys(self.station_side))
        return {
            "그리드 크기": "AMR가 다니는 격자(보관구역 + 통로 + 워크스테이션 줄)의 칸 수와 실제 길이(칸 수 × 셀 크기).",
            "건물 전체 크기": "그리드(보관구역) 바깥에 그림용으로 붙인 구역까지 포함한 크기입니다: "
                         f"워크스테이션이 있는 벽({walls})의 피킹-포장구역, 왼쪽의 입고 도크·입고구역(검수)·반품구역, "
                         "아래쪽의 출고구역·출고 도크. 시뮬레이션에는 보관구역과 워크스테이션만 쓰입니다.",
        }

    def summary(self) -> dict:
        p = self.params
        n_bins = self.n_pods * p["bins_per_pod"]
        used = int(sum(len(s) for s in self.pod_skus))
        cs = p["cell_size"]
        out = {
            "블록 구성": f"{p['block_rows']}행 × {p['block_cols']}열, 블록당 {p['block_w']} × {p['block_h']}칸",
            "통로 폭": f"{p['aisle_width']}칸 ({p['aisle_width'] * cs:.1f} m)",
            "그리드 크기": f"{self.width} × {self.height}칸 ({self.width * cs:.1f} × {self.height * cs:.1f} m)",
        }
        if self.zones:   # 보관구역(격자) + 피킹-포장(스테이션 벽마다)·입고·반품·도크·출고 구역 (구역은 그림용)
            bw = max(z.x1 for z in self.zones) - min(z.x0 for z in self.zones)
            bh = max(z.y1 for z in self.zones) - min(z.y0 for z in self.zones)
            out["건물 전체 크기"] = f"{bw * cs:.1f} × {bh * cs:.1f} m"
        per_side = {sd: self.station_side.count(sd) for sd in dict.fromkeys(self.station_side)}
        return out | {
            "보관 위치 수": self.n_slots,
            "Pod 수 (빈 셀 비율)": f"{self.n_pods} ({100 * (1 - self.n_pods / self.n_slots):.0f}% 비움)",
            "빈 수 (사용/전체)": f"{used:,} / {n_bins:,}",
            "워크스테이션 수": f"{len(self.station_xy)} ("
                          + ", ".join(f"{SIDE_LABEL[sd]} {n}" for sd, n in per_side.items()) + ")",
            "AMR 수": f"{len(self.robot_xy)}대",
        }


def validate_params(p: dict) -> list[str]:
    errs = []
    n_slots, n_pods = slot_counts(p)
    if n_slots > MAX_SLOTS:
        errs.append(f"보관 위치 수({n_slots})가 너무 많습니다. 블록 수나 블록 크기를 줄여 {MAX_SLOTS} 이하로 맞춰 주세요.")
    if n_pods < 1:
        errs.append("빈 셀 비율이 너무 커서 pod가 하나도 없습니다.")
    if n_pods * p["bins_per_pod"] < p["n_skus"]:
        errs.append(f"전체 빈 수(pod {n_pods}개 × {p['bins_per_pod']} = {n_pods * p['bins_per_pod']})가 "
                    f"SKU 수({p['n_skus']})보다 적어 모든 상품을 보관할 수 없습니다. "
                    "블록을 늘리거나, 빈 셀 비율을 줄이거나, pod당 빈 수를 늘려 주세요.")
    if p["warmup_minutes"] >= p["sim_minutes"]:
        errs.append("워밍업 시간은 시뮬레이션 시간보다 짧아야 합니다.")
    if p["max_lines"] < 1:
        errs.append("주문당 최대 라인 수는 1 이상이어야 합니다.")
    return errs


def _copies(n_skus, n_pods, cap, demand) -> np.ndarray:
    total = n_pods * cap
    extra = total - n_skus
    raw = demand * extra
    c = 1 + np.floor(raw).astype(int)
    rem = int(extra - (c - 1).sum())
    if rem > 0:
        frac_order = np.argsort(-(raw - np.floor(raw)))
        c[frac_order[:rem]] += 1
    return np.minimum(c, n_pods)  # 같은 pod에 같은 SKU를 두 번 넣지 않음


def fill_pods(items, pod_order, n_pods, cap, sequential: bool) -> list[set]:
    """items(SKU 목록)를 pod_order 순서대로 pod 빈에 채움. 같은 pod에 같은 SKU 중복 금지."""
    pod_skus = [set() for _ in range(n_pods)]
    load = np.zeros(n_pods, dtype=int)
    m, ptr = len(pod_order), 0
    for sku in items:
        for k in range(m):
            p = pod_order[(ptr + k) % m]
            if load[p] < cap and sku not in pod_skus[p]:
                pod_skus[p].add(int(sku))
                load[p] += 1
                if not sequential:
                    ptr = (ptr + k + 1) % m
                break
        if sequential:
            guard = 0
            while load[pod_order[ptr]] >= cap and guard < m:
                ptr = (ptr + 1) % m
                guard += 1
    return pod_skus


def build_layout(params: dict, storage_policy: str | None = None) -> RMFSLayout:
    errs = validate_params(params)
    if errs:
        raise ValueError("\n".join(errs))
    rng = np.random.default_rng(int(params["seed"]))
    n_slots, n_pods = slot_counts(params)
    cap, n_skus = int(params["bins_per_pod"]), int(params["n_skus"])
    S, R = int(params["n_stations"]), int(params["n_robots"])
    bw, bh = int(params["block_w"]), int(params["block_h"])
    rows, cols, a = int(params["block_rows"]), int(params["block_cols"]), int(params["aisle_width"])
    sides = SIDES[params["station_layout"]]

    # 1) 보관 위치(slot) 격자: 블록(bw×bh) rows×cols개, 블록 사이와 둘레에 폭 a 통로.
    #    스테이션이 있는 벽에는 맨 바깥에 스테이션 줄 1칸을 더 둠
    ox, oy = (1 if "L" in sides else 0) + a, (1 if "B" in sides else 0) + a
    slots = [(ox + c * (bw + a) + dx, oy + r * (bh + a) + dy)
             for r in range(rows) for c in range(cols) for dx in range(bw) for dy in range(bh)]
    slot_xy = np.array(slots, dtype=int)
    width = ox + cols * (bw + a) + (1 if "R" in sides else 0)
    height = oy + rows * (bh + a) + (1 if "T" in sides else 0)

    # 2) 워크스테이션: 고른 벽들에 번갈아 나누고, 각 벽 안에서는 보관구역 길이를 따라 고르게 배치
    x_lo, x_hi = (1 if "L" in sides else 0), width - (1 if "R" in sides else 0)
    y_lo, y_hi = (1 if "B" in sides else 0), height - (1 if "T" in sides else 0)
    station_side = [sides[i % len(sides)] for i in range(S)]
    station_xy = np.zeros((S, 2), dtype=int)
    for sd in sides:
        idx = [i for i in range(S) if station_side[i] == sd]
        for k, i in enumerate(idx):
            if sd in ("B", "T"):
                station_xy[i] = (x_lo + int(round((k + 0.5) * (x_hi - x_lo) / len(idx))), 0 if sd == "B" else height - 1)
            else:
                station_xy[i] = (0 if sd == "L" else width - 1, y_lo + int(round((k + 0.5) * (y_hi - y_lo) / len(idx))))

    # 3) pod 초기 위치: 보관 위치 중 무작위
    pod_slot = rng.choice(len(slot_xy), size=n_pods, replace=False)

    # 4) SKU 보관 배치 (선택한 정책)
    demand = sku_demand(n_skus, params["demand_skew"])
    copies = _copies(n_skus, n_pods, cap, demand)
    dist_to_station = np.abs(slot_xy[pod_slot][:, None, :] - station_xy[None, :, :]).sum(-1).min(1)
    name = storage_policy or RMFS.decisions["storage_assignment"].default
    func = resolve_policy(RMFS, "storage_assignment", name).func
    pod_sets = func(rng=rng, n_pods=n_pods, cap=cap, copies=copies, demand=demand,
                    pod_dist=dist_to_station)
    pod_skus = [frozenset(s) for s in pod_sets]
    sku_pods = [[] for _ in range(n_skus)]
    for p, ss in enumerate(pod_skus):
        for s in ss:
            sku_pods[s].append(p)
    missing = [s for s in range(n_skus) if not sku_pods[s]]
    if missing:
        raise ValueError(f"{len(missing)}개 SKU를 보관하지 못했습니다. pod 수나 빈 수를 늘려 주세요.")

    # 5) AMR 시작 위치: 아래쪽 스테이션 앞 통로(y=1)
    robot_xy = np.stack([rng.integers(x_lo, x_hi, size=R), np.ones(R, dtype=int)], axis=1)

    return RMFSLayout(width, height, slot_xy, station_xy, np.asarray(pod_slot), pod_skus, sku_pods,
                      demand, copies, robot_xy, dict(params),
                      make_zones(width, height, float(params["cell_size"]), sides), station_side,
                      list(sides))
