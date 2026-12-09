"""RMFS 모듈 공개 API.

    from wsim.rmfs import build_layout, run_simulation, run_static
    layout = build_layout(params, storage_policy="random")
    result = run_simulation(params, policies)        # 동적 시뮬레이션
    plan   = run_static(layout, params, n_orders=12)  # 정적 계획: Gurobi vs 휴리스틱
    html   = replay_html(result, 600, 1200)            # 10~20분 구간 AMR 움직임 재생(HTML)
    html3d = replay_html_3d(result, 600, 1200)         # 같은 구간 3D 보기 (Three.js, 인터넷 필요)
"""
import numpy as np

from ..orders import generate_orders, order_kwargs
from ..registry import default_params, default_policies
from .spec import RMFS, KEY
from .layout import build_layout, validate_params, RMFSLayout
from .sim import RMFSSim, Task
from . import policies  # noqa: F401  (정책 등록)
from .policies import solver_size_estimate  # noqa: F401  (솔버 설정 화면의 예상 모델 크기)
from . import my_policies  # noqa: F401  (학생 실습용 예제 정책 등록)
from .static_plan import run_static, STATIC_POD, STATIC_ROBOT
from .replay import replay_html, replay_html_3d, layout_html_3d, REPLAY_HEIGHT, LAYOUT3D_HEIGHT

# 모델 경고 → (고치는 방법, 고칠 창고 설정 그룹). 경고 문장에 앞 글귀가 들어 있으면 시나리오 결과에 [창고 설정에서 고치기]를 붙임
WARN_FIX = [
    ("pod 아래를 지나갔습니다", "블록당 Pod 배치 — 가로를 3칸 미만(보통 2칸)으로 줄이면 모든 pod가 통로에 닿아 사라집니다.", "창고 구조"),
    ("빈 셀 비율이 0이라", "빈 셀 비율을 5% 이상으로 두면 반납할 빈 자리가 생깁니다.", "창고 구조"),
    ("시뮬레이션 종료 이후에 도착하는 주문", "시뮬레이션(Heuristic) 페이지 ③ 실행의 시뮬레이션 시간을 늘려 보세요.", None),
]


def make_orders(layout, params):
    rng = np.random.default_rng(int(params["seed"]) + 1)
    return generate_orders(rng, layout.demand, params["orders_per_hour"], params["sim_minutes"] * 60.0,
                           params["mean_lines"], params["max_lines"], **order_kwargs(params))


def run_simulation(params: dict | None = None, policies: dict | None = None,
                   orders=None, layout: RMFSLayout | None = None) -> dict:
    p = default_params(RMFS)
    p.update(params or {})
    pol = default_policies(RMFS)
    pol.update(policies or {})
    if layout is None:
        layout = build_layout(p, pol["storage_assignment"])
    if orders is None:
        orders = make_orders(layout, p)
    res = RMFSSim(layout, orders, p, pol).run()
    res["layout"] = layout
    return res


import sys as _sys
RMFS.api = _sys.modules[__name__]
