"""wsim: 로봇 창고 시뮬레이션 콘솔 엔진."""
from .registry import WAREHOUSE_TYPES, default_params, default_policies  # noqa: F401
from . import rmfs  # noqa: F401  (RMFS 등록)

__version__ = "0.1.0"
