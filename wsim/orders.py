"""작업 지시(주문) 생성.

- 도착 방식: 포아송(지수 간격) 또는 웨이브(정해진 간격마다 주문 묶음이 한꺼번에 도착)
- 주문당 라인 수: 기하분포(1부터, 평균을 맞추고 최대값에서 자름)
- 라인당 수량: 항상 1개 (라인 하나 = SKU 하나를 1개 피킹)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ARRIVAL_MODES = {"poisson": "포아송 (무작위 간격)", "wave": "웨이브 (묶음 도착)"}


@dataclass
class Order:
    id: int
    arrival: float          # 초
    skus: list[int]
    label: str = ""


def sku_demand(n_skus: int, skew: float) -> np.ndarray:
    """Zipf 형태의 SKU 수요 확률. skew=0이면 균등, 클수록 소수 SKU에 수요가 몰림."""
    ranks = np.arange(1, n_skus + 1, dtype=float)
    w = ranks ** (-float(skew))
    return w / w.sum()


def draw_lines(rng, mean: float) -> int:
    """주문당 라인 수: 1부터 시작하는 기하분포, 평균 = mean."""
    mean = max(float(mean), 1.0)
    return 1 if mean <= 1.0 else int(rng.geometric(1.0 / mean))


def _draw_skus(rng, probs, mean_lines, max_lines) -> list[int]:
    k = int(min(draw_lines(rng, mean_lines), max_lines, len(probs)))
    draws = rng.choice(len(probs), size=k * 4, p=probs)
    seen, out = set(), []
    for d in draws:
        d = int(d)
        if d not in seen:
            seen.add(d)
            out.append(d)
            if len(out) == k:
                break
    return out


def arrival_times(rng, mode, orders_per_hour, horizon_s, wave_minutes=15.0) -> list[float]:
    """주문 도착 시각(초). poisson: 지수 간격, wave: wave_minutes마다 묶음 도착."""
    rate = max(float(orders_per_hour), 1e-9)
    if mode == "wave":
        w = max(float(wave_minutes), 1e-6) * 60.0
        per = rate * w / 3600.0          # 웨이브당 주문 수(소수점은 다음 웨이브로 넘김)
        out, k = [], 0
        while k * w < horizon_s:
            n = int(np.floor((k + 1) * per) - np.floor(k * per))
            out += [k * w] * n
            k += 1
        return out
    out, t, gap = [], 0.0, 3600.0 / rate
    while True:
        t += rng.exponential(gap)
        if t >= horizon_s:
            return out
        out.append(t)


def generate_orders(rng, probs, orders_per_hour, horizon_s, mean_lines, max_lines, arrival="poisson",
                    wave_minutes=15.0) -> list[Order]:
    """주문 생성: 도착 방식에 따라 시각을 정하고, 주문마다 라인 수·SKU를 뽑음."""
    orders = []
    for t in arrival_times(rng, arrival, orders_per_hour, horizon_s, wave_minutes):
        oid = len(orders)
        orders.append(Order(oid, float(t), _draw_skus(rng, probs, mean_lines, max_lines), f"O{oid}"))
    return orders


def generate_batch(rng, probs, n_orders, mean_lines, max_lines) -> list[Order]:
    """정적 계획용: 시각 0에 한꺼번에 들어온 주문 묶음."""
    return [Order(i, 0.0, _draw_skus(rng, probs, mean_lines, max_lines), f"O{i}") for i in range(int(n_orders))]


def order_kwargs(params: dict) -> dict:
    """파라미터 딕셔너리 → generate_orders의 도착 방식 인자."""
    return {"arrival": params.get("arrival_mode", "poisson"), "wave_minutes": params.get("wave_minutes", 15.0)}
