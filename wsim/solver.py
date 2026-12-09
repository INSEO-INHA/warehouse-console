"""Gurobi 사용 가능 여부 확인과 공용 환경.

Gurobi는 선택 의존성입니다. 설치되어 있지 않거나 라이선스가 없으면
Gurobi 정책만 꺼지고 나머지 기능은 그대로 동작합니다.
환경변수 WSIM_DISABLE_GUROBI=1 로 강제로 끌 수도 있습니다(수업 중 비교용).
"""
from __future__ import annotations

import os
from functools import lru_cache

RESTRICTED_LIMIT = 2000  # pip 기본(제한) 라이선스의 변수·제약 개수 한도
SIZE_LIMIT_ERRNO = 10010

_ENV = None


def get_env():
    global _ENV
    if _ENV is None:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        _ENV = env
    return _ENV


def new_model(name: str = "m"):
    import gurobipy as gp
    return gp.Model(name, env=get_env())


@lru_cache(maxsize=1)
def gurobi_status() -> dict:
    if os.environ.get("WSIM_DISABLE_GUROBI") == "1":
        return {"available": False, "restricted": None, "version": None,
                "message": "WSIM_DISABLE_GUROBI=1 설정으로 Gurobi가 꺼져 있습니다."}
    try:
        import gurobipy as gp
    except ImportError:
        return {"available": False, "restricted": None, "version": None,
                "message": "gurobipy가 설치되어 있지 않습니다 (pip install gurobipy)."}
    try:
        get_env()
        version = ".".join(map(str, gp.gurobi.version()))
    except Exception as e:  # 라이선스 문제 등
        return {"available": False, "restricted": None, "version": None,
                "message": f"Gurobi 환경을 시작할 수 없습니다: {e}"}
    restricted = False
    try:
        m = new_model("probe")
        m.addVars(RESTRICTED_LIMIT + 1)
        m.optimize()
    except gp.GurobiError as e:
        if getattr(e, "errno", None) == SIZE_LIMIT_ERRNO:
            restricted = True
        else:
            return {"available": False, "restricted": None, "version": version,
                    "message": f"Gurobi 실행 오류: {e}"}
    msg = f"Gurobi {version} 사용 가능"
    if restricted:
        msg += f" (제한 라이선스: 변수·제약 {RESTRICTED_LIMIT}개 이하 모델만 풀 수 있음)"
    return {"available": True, "restricted": restricted, "version": version, "message": msg}


def gurobi_ok() -> bool:
    return gurobi_status()["available"]


def is_size_limit_error(e: Exception) -> bool:
    return getattr(e, "errno", None) == SIZE_LIMIT_ERRNO
