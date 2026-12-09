"""화면 없이 코드로 시뮬레이션 실행하기.

이 함수들이 나중에 LLM 에이전트(Claude tool use / MCP 서버)의 '도구'가 됩니다.
실행:  python examples/headless_run.py   (프로젝트 폴더에서)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wsim.rmfs import build_layout, run_simulation, run_static  # noqa: E402
from wsim import default_params  # noqa: E402
from wsim.rmfs import RMFS  # noqa: E402

# 1) 동적 시뮬레이션: AMR 대수를 바꿔 가며 처리량 확인
print("AMR 수 | 처리량(주문/h) | 평균 사이클(분) | 스테이션 가동률(%)")
for n in [5, 10, 15, 20, 25]:
    res = run_simulation({"n_robots": n, "orders_per_hour": 800},
                         {"pod_selection": "max_cover", "robot_assignment": "nearest"})
    k = res["kpi"]
    print(f"{n:6d} | {k['처리량 (주문/시간)']:14.1f} | {k['평균 주문 사이클 타임 (분)']:14.2f} | "
          f"{k['스테이션 평균 가동률 (%)']:15.1f}")

# 2) 정적 계획: Gurobi 최적해 vs 휴리스틱
params = default_params(RMFS)
layout = build_layout(params)
plan = run_static(layout, params, n_orders=12, n_robots=4)
print()
for r in plan["heuristics"]:
    print(f"{r['method']:45s} makespan {r['makespan']:7.1f} s")
if plan["milp"] and plan["milp"].get("ok"):
    print(f"{'Gurobi MILP':45s} makespan {plan['milp']['makespan']:7.1f} s  ({plan['milp']['message']})")
else:
    print("Gurobi:", plan["milp"]["message"] if plan["milp"] else "사용 안 함")
