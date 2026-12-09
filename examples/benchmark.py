"""포트폴리오용 벤치마크: README의 결과 표와 그래프를 다시 만든다.

시뮬레이터 코드는 건드리지 않고 공개 API(run_simulation, run_static)만 부른다.
실행:  python examples/benchmark.py            (프로젝트 폴더에서, 약 수 분)
결과:  docs/benchmark/*.csv, docs/images/*.png
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wsim import default_params  # noqa: E402
from wsim.rmfs import RMFS, build_layout, run_simulation, run_static  # noqa: E402
from wsim.solver import gurobi_ok  # noqa: E402

SEEDS = list(range(42, 52))  # 10 seeds
OUT_CSV = os.path.join(ROOT, "docs", "benchmark")
OUT_IMG = os.path.join(ROOT, "docs", "images")
os.makedirs(OUT_CSV, exist_ok=True)
os.makedirs(OUT_IMG, exist_ok=True)

TP = "처리량 (주문/시간)"
CT = "평균 주문 사이클 타임 (분)"
P95 = "P95 주문 사이클 타임 (분)"
AMR_U = "AMR 평균 가동률 (%)"
ST_U = "스테이션 평균 가동률 (%)"
DIST = "AMR 1대당 주행거리 (m/시간)"
EMPTY = "빈차 주행 비율 (%)"
PPV = "Pod 방문당 피킹 라인 수"
MS = "의사결정 평균 계산시간 (ms)"

PURPLE, GREY, ORANGE = "#6D4AFF", "#9AA0A6", "#E8710A"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


def kpis(params, policies):
    rows = []
    for s in SEEDS:
        k = run_simulation({**params, "seed": s}, policies)["kpi"]
        rows.append({key: float(v) for key, v in k.items()})
    return pd.DataFrame(rows)


def mean_std(df, col):
    return df[col].mean(), df[col].std(ddof=1)


# ---------------------------------------------------------------- 1) AMR 대수 스윕
def amr_sweep():
    out = []
    for n in [5, 10, 15, 20, 25, 30]:
        df = kpis({"n_robots": n, "orders_per_hour": 800}, {})
        out.append({"AMR": n,
                    "throughput_mean": df[TP].mean(), "throughput_std": df[TP].std(ddof=1),
                    "cycle_min_mean": df[CT].mean(), "cycle_min_std": df[CT].std(ddof=1),
                    "amr_util": df[AMR_U].mean(), "station_util": df[ST_U].mean()})
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(OUT_CSV, "amr_sweep.csv"), index=False)

    fig, ax1 = plt.subplots(figsize=(7, 3.6))
    ax1.errorbar(t["AMR"], t["throughput_mean"], yerr=t["throughput_std"], color=PURPLE, marker="o",
                 capsize=3, label="Throughput (orders/h)")
    ax1.axhline(800, color=GREY, ls="--", lw=1)
    ax1.text(t["AMR"].iloc[0], 810, "order arrival rate 800/h", color=GREY, fontsize=8)
    ax1.set_xlabel("Number of AMRs")
    ax1.set_ylabel("Throughput (orders/h)", color=PURPLE)
    ax2 = ax1.twinx()
    ax2.plot(t["AMR"], t["station_util"], color=ORANGE, marker="s", label="Station utilization (%)")
    ax2.set_ylabel("Station utilization (%)", color=ORANGE)
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)
    ax1.set_title("AMR fleet sizing — throughput saturates as stations become the bottleneck", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_IMG, "amr_sweep.png"))
    plt.close(fig)
    return t


# ---------------------------------------------------------- 2) 정책 조합 비교 (규칙 vs Gurobi)
def policy_compare(use_gurobi):
    base = {"n_robots": 15, "orders_per_hour": 600}
    combos = [
        ("FCFS + nearest pod / FCFS robot", {"pod_selection": "fcfs_nearest", "robot_assignment": "fcfs"}),
        ("Max-cover greedy / nearest robot", {"pod_selection": "max_cover", "robot_assignment": "nearest"}),
        ("Max-cover greedy / Hungarian", {"pod_selection": "max_cover", "robot_assignment": "hungarian"}),
    ]
    if use_gurobi:
        combos.append(("Gurobi MILP cover / Hungarian",
                       {"pod_selection": "gurobi_cover", "robot_assignment": "hungarian"}))
    out = []
    for name, pol in combos:
        df = kpis(base, pol)
        row = {"policy": name}
        for label, col in [("throughput", TP), ("cycle_min", CT), ("p95_cycle_min", P95),
                           ("lines_per_pod_visit", PPV), ("amr_km_per_h", DIST), ("empty_travel_pct", EMPTY),
                           ("decision_ms", MS)]:
            m, s = mean_std(df, col)
            if label == "amr_km_per_h":
                m, s = m / 1000, s / 1000
            row[label + "_mean"], row[label + "_std"] = m, s
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(OUT_CSV, "policy_compare.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    colors = [GREY, GREY, GREY, PURPLE][: len(t)]
    if not use_gurobi:
        colors = [GREY] * (len(t) - 1) + [PURPLE]
    for ax, (label, title) in zip(axes, [("lines_per_pod_visit", "Lines picked per pod visit ↑"),
                                         ("cycle_min", "Mean order cycle time (min) ↓"),
                                         ("amr_km_per_h", "AMR travel (km/h per robot) ↓")]):
        ax.barh(range(len(t)), t[label + "_mean"], xerr=t[label + "_std"], color=colors, capsize=3)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t["policy"] if ax is axes[0] else [""] * len(t), fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
    fig.suptitle("Decision policies — 15 AMRs, 600 orders/h, 10 seeds (mean ± sd)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_IMG, "policy_compare.png"))
    plt.close(fig)
    return t


# ---------------------------------------------------------- 3) 정적 계획: 휴리스틱 vs MILP 최적해
def static_gap():
    out = []
    for s in SEEDS:
        p = default_params(RMFS)
        p["seed"] = s
        layout = build_layout(p)
        plan = run_static(layout, p, n_orders=12, n_robots=4)
        best_h = min(plan["heuristics"], key=lambda r: r["makespan"])
        row = {"seed": s, "best_heuristic": best_h["method"], "heuristic_makespan_s": best_h["makespan"]}
        milp = plan.get("milp") or {}
        if milp.get("ok"):
            row["milp_makespan_s"] = milp["makespan"]
            row["gap_pct"] = (best_h["makespan"] - milp["makespan"]) / milp["makespan"] * 100
            row["milp_status"] = milp.get("message", "")
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(OUT_CSV, "static_gap.csv"), index=False)
    return t


if __name__ == "__main__":
    t0 = time.time()
    ok = gurobi_ok()
    print("Gurobi:", ok)
    print(amr_sweep().round(2).to_string(index=False))
    print(policy_compare(ok).round(3).to_string(index=False))
    if ok:
        print(static_gap().round(2).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")
