"""창고 타입과 의사결정 정책(휴리스틱/솔버)을 등록하는 레지스트리.

- 창고 타입(RMFS, ACR, RCSRS ...)은 `register_warehouse`로 등록합니다.
- 각 창고 타입은 여러 '의사결정 항목(decision)'을 가집니다. 예: Pod 선택, 로봇 배정.
- 각 의사결정 항목에는 여러 '정책(policy)'이 붙습니다. 예: 최근접, 최대 커버, Gurobi.
- 새 휴리스틱은 함수 하나를 만들고 `@register_policy(...)`만 붙이면 콘솔 드롭다운에 자동으로 나타납니다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Param:
    key: str
    label: str
    default: Any
    min: Any = None
    max: Any = None
    step: Any = None
    group: str = "창고 설비"
    help: str = ""
    options: dict | None = None  # 선택형 파라미터: {값: 화면 표시 이름}. 있으면 콘솔에 드롭다운으로 나옴
    section: str = ""   # 같은 그룹 안의 소제목(카드). 레이아웃 설정 탭에서 카드로 묶어 보여 줌
    widget: str = ""    # "" 기본 / "radio" 선택지를 버튼처럼 / "slider" 슬라이더
    used_by: tuple | None = None  # (의사결정, 정책): 그 정책 카드 안에 그리고, 그 정책을 골랐을 때만 입력 가능
    note: Any = None    # 입력칸 아래 한 줄 안내 (문자열 또는 값 → 문자열 함수). 화면 표시용
    scale: float = 1.0  # 화면 표시 배율 (예: 비율 0.15를 15%로 보이려면 100). 저장 값은 그대로
    enabled_if: tuple | None = None  # (다른 파라미터 key, 값): 그 값일 때만 입력 가능 (예: 도착 방식이 웨이브일 때만)
    # 화면 툴팁(ⓘ)용: help(항목 설명) 다음에 선택지별 설명, 늘리면/줄이면 효과. AI 도우미는 help만 씀
    choices: dict | None = None  # 선택형: {값: 그 선택지 설명}
    more: str = ""      # ▲ 늘리면 어떻게 되는지
    less: str = ""      # ▼ 줄이면 어떻게 되는지
    change: str = ""    # 크기에 방향이 없는 값(시드 등): 바꾸면 어떻게 되는지

    @property
    def short_label(self) -> str:
        """단위 표기를 뺀 이름 ('AMR 수 (대)' → 'AMR 수'). 실험 이름·문장에 씀."""
        import re
        return re.sub(r"\s*\((대|개|칸|m|분|건|라인|Pod|%|주문/시간|s|초)\)$", "", self.label)

    @property
    def tooltip(self) -> str:
        """화면 툴팁: 항목 설명 → (선택형) 선택지별 설명 → ▲ 늘리면 / ▼ 줄이면 (마크다운, 문단마다 줄바꿈)."""
        parts = [self.help] if self.help else []
        if self.choices and self.options:
            parts.append("\n".join(f"- **{self.options.get(k, k)}**: {v}" for k, v in self.choices.items()))
        if self.more:
            parts.append(f"▲ **늘리면**: {self.more}")
        if self.less:
            parts.append(f"▼ **줄이면**: {self.less}")
        if self.change:
            parts.append(f"▲▼ **바꾸면**: {self.change}")
        return "\n\n".join(parts)

    @property
    def is_float(self) -> bool:
        return isinstance(self.default, float)


@dataclass
class Policy:
    name: str
    label: str
    func: Callable
    description: str = ""
    requires_gurobi: bool = False
    demo: bool = False   # 화면에 '데모' 배지 (연동 구조를 보여주는 예시 정책)


@dataclass
class Decision:
    key: str
    label: str
    description: str = ""
    policies: dict[str, Policy] = field(default_factory=dict)
    default: str | None = None
    group: str = ""   # 비우면 시뮬레이션 탭 '의사결정 정책'에, 창고 설정 그룹 이름이면 그 세부 탭에 카드로 그림
    scope: str = ""   # 툴팁에 넣을 적용 범위 한 문장 (비우면 '최적화 페이지에서도 기본값으로 사용됨' 문장)
    stage: str = ""   # 결정 지점 (시뮬레이션 탭에서 같은 결정 지점끼리 한 카드로 묶음)
    section: str = ""  # 창고 설정 페이지에서 이 정책 드롭다운을 넣을 카드(소제목). 비우면 따로 카드


@dataclass
class WarehouseType:
    key: str
    label: str
    description: str
    available: bool = True
    params: list[Param] = field(default_factory=list)
    decisions: dict[str, Decision] = field(default_factory=dict)
    planned: list[str] = field(default_factory=list)  # 준비 중인 타입의 예정 기능
    main_groups: list = field(default_factory=list)  # 이 그룹들은 사이드바 대신 가운데 '창고 설정' 페이지의 세부 탭으로 그림
    layout_group: str | None = None  # 레이아웃 그룹 (main_groups 중 하나). 바뀌면 레이아웃을 다시 만듦을 안내
    sim_groups: list = field(default_factory=list)   # 이 그룹들은 시뮬레이션 탭 설정의 세부 탭으로 그림
    solver_group: str | None = None  # 솔버 설정 그룹: Gurobi 정책을 하나라도 골랐을 때만 '의사결정 정책' 탭에 보임
    chat_examples: list = field(default_factory=list)  # LLM 대화창 예시: [(문장, {"changes": [...], ...}), ...]
    run_summary: dict = field(default_factory=dict)  # 실행 버튼 요약: 파라미터 key → 형식 (예: "AMR {}대")
    run_group: str | None = None  # 실행 단위 설정 그룹(시뮬레이션 시간·워밍업·시작 시드): 두 실행 탭의 '③ 실행'에 그림
    name_parts: dict = field(default_factory=dict)  # 시나리오 자동 이름: {"params": {key: 형식}, "decisions": [의사결정 key]}
    presets: dict = field(default_factory=dict)  # 창고 설정 '예시 불러오기': 이름 → {파라미터 key: 값}
    input_checks: Any = None  # params → [(관련 key 목록, 안내 문장)]: 입력칸 빨간 테두리 + 미리보기 경고 (계산에는 영향 없음)
    # 창고 설정 미리보기 아래쪽 요약을 하위 탭(그룹)별로 바꿈: 그룹 → fn(params, layout) →
    # {"title", "items": [(항목, 값, 툴팁)], "curve": 순위별 수요 배열 | None, "curve_caption", "notes": [문장]}. 없는 그룹은 레이아웃 요약
    previews: dict = field(default_factory=dict)
    api: Any = None  # build_layout / run_simulation / run_static 을 제공하는 모듈


WAREHOUSE_TYPES: dict[str, WarehouseType] = {}


def register_warehouse(wt: WarehouseType) -> WarehouseType:
    WAREHOUSE_TYPES[wt.key] = wt
    return wt


def register_policy(warehouse: str, decision: str, name: str, label: str,
                    description: str = "", requires_gurobi: bool = False,
                    default: bool = False, demo: bool = False):
    """정책 등록 데코레이터.

    예)
        @register_policy("RMFS", "pod_selection", "my_rule", "나의 규칙", "설명")
        def my_rule(sim, idle_robots, max_tasks):
            ...
    """
    def deco(func: Callable) -> Callable:
        wt = WAREHOUSE_TYPES[warehouse]
        dec = wt.decisions[decision]
        dec.policies[name] = Policy(name, label, func, description, requires_gurobi, demo)
        if default or dec.default is None:
            dec.default = name
        return func
    return deco


def default_params(wt: WarehouseType) -> dict:
    return {p.key: p.default for p in wt.params}


def default_policies(wt: WarehouseType) -> dict:
    return {k: d.default for k, d in wt.decisions.items()}


def resolve_policy(wt: WarehouseType, decision: str, name: str) -> Policy:
    dec = wt.decisions.get(decision)
    if dec is None:
        raise KeyError(f"'{wt.key}'에는 '{decision}' 의사결정 항목이 없습니다.")
    if name not in dec.policies:
        raise KeyError(f"'{dec.label}'에 '{name}' 정책이 없습니다. 가능: {list(dec.policies)}")
    return dec.policies[name]
