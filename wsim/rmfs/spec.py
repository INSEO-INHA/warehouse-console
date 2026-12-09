"""RMFS 창고 타입 정의: 입력 파라미터와 의사결정 항목."""
import numpy as np

from ..orders import ARRIVAL_MODES
from ..registry import Decision, Param, WarehouseType, register_warehouse

KEY = "RMFS"
G_LAYOUT, G_EQUIP, G_ORDER, G_OPS, G_POL = "창고 구조", "설비·재고", "주문 프로필", "처리 시간", "정책 세부 설정"
G_SOLVER, G_RUN = "솔버 설정", "실행 설정"
STATION_LAYOUTS = {"one": "한쪽 벽 (아래)", "two": "양쪽 벽 (위·아래)", "four": "사방 (네 벽)"}

PARAMS = [
    # 툴팁(ⓘ) = help(항목 설명) → choices(선택지별) → more(▲ 늘리면) / less(▼ 줄이면). 화면 표시용 문구는 registry.Param.tooltip이 조립
    # ① 창고 구조 — 저장 블록: 보관 위치(셀) 수 = 블록 행 × 열 × 블록 가로 × 세로, Pod 수 = 보관 위치 × (1 − 빈 셀 비율)
    Param("block_rows", "블록 수 — 행 (개)", 3, 1, 40, 1, G_LAYOUT, "보관구역에서 세로 방향으로 쌓이는 블록 줄 수.", section="저장 블록",
          more="보관 위치와 Pod가 늘어 더 많은 SKU를 담을 수 있지만, 보관구역이 세로로 길어져 먼 Pod까지 이동 거리가 늘어납니다.",
          less="보관구역이 작아져 이동 거리가 줄지만, 담을 수 있는 SKU가 줄어 너무 적으면 레이아웃을 만들 수 없습니다."),
    Param("block_cols", "블록 수 — 열 (개)", 8, 1, 60, 1, G_LAYOUT, "보관구역에서 가로 방향으로 늘어서는 블록 수.", section="저장 블록",
          more="보관 위치와 Pod가 늘지만, 보관구역이 가로로 넓어져 스테이션에서 먼 Pod까지의 이동이 길어집니다.",
          less="이동 거리는 짧아지지만 보관 용량이 줄어듭니다."),
    Param("block_w", "블록당 Pod 배치 — 가로 (칸)", 2, 1, 10, 1, G_LAYOUT, "블록 하나에 가로로 붙여 놓는 Pod 수. 실제 RMFS는 보통 2칸.",
          section="저장 블록",
          note=lambda v: "3칸 이상이면 가운데 pod는 통로에 닿지 않음 (pod 아래 통과 경고)" if v >= 3 else None,
          more="통로 대비 보관 밀도가 높아집니다. 3칸 이상이면 가운데 열 Pod는 통로에 닿지 않아, 그 Pod만 예외로 AMR이 Pod 아래를 지나가며 경고가 남습니다.",
          less="모든 Pod가 통로에 닿아 꺼내기 쉽지만, 같은 보관 위치 수에 통로가 늘어 창고가 커집니다."),
    Param("block_h", "블록당 Pod 배치 — 세로 (칸)", 5, 1, 20, 1, G_LAYOUT, "블록 하나에 세로로 붙여 놓는 Pod 수.", section="저장 블록",
          more="블록이 길어져 보관 밀도가 높아지지만, 가로지르는 통로가 드물어져 돌아가는 거리가 늘 수 있습니다.",
          less="가로 통로가 자주 생겨 길이 짧아지지만, 같은 용량에 창고가 커집니다."),
    Param("empty_ratio", "빈 셀 비율 (%)", 0.15, 0.0, 0.9, 0.05, G_LAYOUT,
          "보관 위치 중 Pod 없이 비워 두는 비율(1 − 저장 밀도). Pod 수 = 보관 위치 수 × (1 − 비율).", section="저장 블록",
          widget="slider", scale=100.0, note=lambda v: "0% = 모든 보관 위치에 pod를 둠" if not v else None,
          more="Pod 수가 줄어 보관 용량이 줄지만, Pod를 반납할 빈자리가 많아져 '스테이션 근처 빈 위치'·'회전율 기반' 반납 정책이 제 효과를 냅니다.",
          less="같은 공간에 Pod를 더 넣습니다. 0이면 반납할 빈자리가 이동 중인 Pod 수(대략 AMR 수)만큼뿐이라 반납 정책 효과가 거의 없고 경고가 남습니다."),
    # ① 창고 구조 — 통로·격자
    Param("aisle_width", "통로 폭 (칸)", 1, 1, 5, 1, G_LAYOUT, "블록 사이와 보관구역 둘레 통로의 폭.", section="통로·격자",
          more="창고가 커져 이동 거리가 늘어납니다. '예약 기반' 경로처럼 충돌을 피하는 정책에서는 비켜 갈 길이 늘어 막힘이 줄 수 있습니다.",
          less="이동 거리가 짧아집니다. 최소는 1칸입니다."),
    Param("cell_size", "셀 크기 (m)", 1.2, 0.5, 3.0, 0.1, G_LAYOUT,
          "그리드 한 칸의 실제 길이(대략 Pod 한 변). 한 칸 이동 시간 = 셀 크기 ÷ AMR 속도.", section="통로·격자",
          more="칸 수는 그대로인데 실제 거리와 이동 시간이 길어집니다(주행거리·사이클 타임 증가).",
          less="같은 격자에서 이동 시간이 짧아집니다."),
    # ① 창고 구조 — 워크스테이션
    Param("station_layout", "워크스테이션 위치", "one", group=G_LAYOUT, options=STATION_LAYOUTS,
          help="스테이션을 놓을 벽. 스테이션은 고른 벽들에 번갈아 놓이고, 각 벽 안에서는 고르게 띄웁니다.", section="워크스테이션", widget="radio",
          choices={"one": "모든 스테이션이 아래 벽에 있습니다. 위쪽 Pod는 멀리 이동해야 합니다.",
                   "two": "위·아래 벽에 나눠 놓아, Pod에서 가장 가까운 스테이션까지의 평균 거리가 줄어듭니다.",
                   "four": "네 벽 모두에 놓아 평균 거리가 가장 짧지만, 둘레 구역이 늘어 건물이 커집니다."}),
    Param("n_stations", "워크스테이션 수 (대)", 4, 1, 20, 1, G_LAYOUT,
          "피킹 작업자가 서 있는 스테이션 수. 스테이션마다 작업자 1명이 Pod 하나씩 피킹합니다.", section="워크스테이션",
          more="동시에 피킹하는 곳이 늘어 처리 능력이 커지고 스테이션 병목이 줄어듭니다. 대신 AMR이 여러 곳으로 나뉘어 스테이션 가동률은 낮아질 수 있습니다.",
          less="스테이션 가동률이 올라가고, 85%를 넘으면 스테이션이 병목이 됩니다."),
    Param("station_buffer", "스테이션 앞 대기 버퍼 (Pod)", 5, 1, 50, 1, G_LAYOUT,
          "피킹 중인 Pod 말고 스테이션에 배정해 둘 수 있는 Pod 수(오는 중 + 줄 서서 대기). "
          "꽉 차면 그 스테이션으로는 새 Pod를 보내지 않습니다.", section="워크스테이션",
          more="다음 Pod가 미리 와 있어 스테이션이 쉬는 시간이 줄지만, 줄 서서 기다리는 AMR이 늘어 AMR이 묶입니다.",
          less="AMR이 덜 묶이지만, Pod가 늦게 오면 작업자가 기다립니다."),
    Param("station_capacity", "스테이션당 동시 처리 주문 수 (건)", 6, 1, 30, 1, G_LAYOUT,
          "스테이션 한 곳에 동시에 열어 둘 수 있는 주문(오더 슬롯) 수. 꽉 차면 새 주문은 대기열(backlog)에서 기다립니다.",
          section="워크스테이션",
          more="열린 주문이 많아져 Pod 한 번 방문에 여러 주문의 라인을 처리할 가능성이 커지지만(Pod 방문당 처리 라인 수 증가), 주문 하나가 끝나는 시간은 길어질 수 있습니다.",
          less="주문이 빨리 닫히지만, 슬롯이 금방 차서 대기 주문이 쌓이기 쉽습니다."),
    # ② 설비·재고
    Param("bins_per_pod", "Pod당 빈 수 (개)", 8, 1, 40, 1, G_EQUIP, "Pod 한 개에 들어가는 빈(칸) 수. 빈 하나에 SKU 하나가 들어갑니다.",
          section="Pod·SKU",
          more="전체 빈이 늘어 인기 SKU를 여러 Pod에 복제해 둘 여유가 생기고, Pod 한 번에 처리할 수 있는 라인이 늘어납니다.",
          less="전체 빈이 SKU 수보다 적어지면 레이아웃을 만들 수 없습니다."),
    Param("n_skus", "상품(SKU) 수 (개)", 500, 1, 50000, 50, G_EQUIP,
          "보관하는 상품 종류 수. 전체 빈 수(Pod × 빈)보다 많을 수 없고, 남는 빈은 수요가 많은 SKU의 복제 보관에 씁니다.", section="Pod·SKU",
          more="수요가 여러 SKU로 흩어지고 복제할 빈 여유가 줄어, Pod 한 번 방문에 처리하는 라인이 줄고 Pod 방문이 늘어납니다.",
          less="복제가 늘어 가까운 Pod에서 찾을 가능성이 커집니다."),
    Param("n_robots", "AMR 수 (대)", 15, 1, 300, 1, G_EQUIP,
          "Pod를 들어 나르는 로봇 수. 시작 위치는 보관구역 통로에 고르게 둡니다. AMR 속도는 시뮬레이션(Heuristic) 페이지 ① 처리 시간에서 정합니다.",
          section="AMR",
          more="운반 능력이 커져 처리량이 오르고 사이클 타임이 줄어듭니다. 다만 스테이션이 병목이면 더 늘려도 효과가 없고 AMR 가동률만 떨어집니다.",
          less="AMR 가동률이 올라가고, 85%를 넘으면 AMR이 병목이 되어 대기 주문이 쌓입니다."),
    # ③ 주문 프로필 — 주문 도착
    Param("arrival_mode", "주문 도착 방식", "poisson", group=G_ORDER, options=ARRIVAL_MODES,
          help="주문이 들어오는 시간 패턴. 평균 주문량은 두 방식이 같습니다.", section="주문 도착", widget="radio",
          choices={"poisson": "주문이 하나씩 무작위 간격으로 들어옵니다(평균 = 시간당 주문량). 일반적인 이커머스 주문 흐름에 가깝습니다.",
                   "wave": "웨이브 간격마다 그동안 쌓인 주문이 한꺼번에 들어옵니다. 웨이브 직후 대기 주문이 크게 늘었다가 줄어드는 모양이 됩니다."}),
    Param("orders_per_hour", "시간당 주문량 (주문/시간)", 400, 1, 20000, 50, G_ORDER,
          "도착 방식과 관계없이 한 시간에 들어오는 평균 주문 수.", section="주문 도착",
          more="부하가 커져 AMR·스테이션 가동률이 오르고, 처리 능력을 넘으면 대기 주문이 계속 늘어납니다(포화).",
          less="여유가 생겨 처리량이 주문량과 같아지고(수요 제한), 설정을 바꿔도 처리량 차이가 잘 안 보입니다."),
    Param("wave_minutes", "웨이브 간격 (분)", 15.0, 1.0, 240.0, 1.0, G_ORDER,
          "도착 방식이 '웨이브'일 때만 씁니다. 웨이브당 주문 수 = 시간당 주문량 × 간격 ÷ 60.", section="주문 도착",
          enabled_if=("arrival_mode", "wave"),
          more="한 번에 몰려오는 주문이 커져 순간 대기 주문과 사이클 타임의 최댓값(P95)이 커집니다.",
          less="묶음이 작아져 포아송 방식처럼 고르게 들어오는 쪽에 가까워집니다."),
    # ③ 주문 프로필 — 주문 구성
    Param("mean_lines", "주문당 평균 라인 수 (라인)", 2.5, 1.0, 20.0, 0.5, G_ORDER,
          "주문 하나에 담긴 상품 줄(라인) 수의 평균. 1라인 주문이 가장 많고 긴 꼬리를 가진 기하분포이며, 라인당 수량은 항상 1개입니다.",
          section="주문 구성",
          more="처리할 라인이 늘어(라인 수/시간 = 주문량 × 평균 라인 수) 부하가 커지고, 주문 하나를 끝내려 여러 Pod를 기다려야 해 사이클 타임이 길어집니다.",
          less="1라인 주문이 많아져 주문이 빨리 끝납니다."),
    Param("max_lines", "주문당 최대 라인 수 (라인)", 8, 1, 50, 1, G_ORDER,
          "한 주문의 라인 수 상한. 뽑은 라인 수가 이 값을 넘으면 이 값으로 자릅니다.", section="주문 구성",
          more="긴 꼬리 주문이 남아 일부 주문의 사이클 타임이 매우 길어질 수 있습니다.",
          less="잘리는 주문이 많아져 실제 평균 라인 수가 설정보다 작아집니다. 평균보다 작으면 빨간 테두리로 알려 줍니다."),
    Param("demand_skew", "수요 편중도 (Zipf α)", 1.0, 0.0, 2.0, 0.1, G_ORDER,
          "주문이 일부 인기 SKU에 얼마나 몰리는지. 0이면 모든 SKU 수요가 같고, 클수록 소수 인기 SKU에 몰립니다. Pod 색도 이 값으로 정해집니다.",
          section="주문 구성", widget="slider",
          note=lambda v: "0 = 모든 SKU 수요가 같음" if not v else None,
          more="인기 SKU가 담긴 Pod 한 번 방문에 여러 라인을 처리할 가능성이 커지고, ABC 배치·복제의 효과가 커집니다. 대신 인기 Pod에 요청이 몰립니다.",
          less="수요가 고르게 퍼져 Pod 방문당 처리 라인이 줄고 Pod 방문 횟수가 늘어납니다."),
    # 실행 설정: 두 실행 페이지(시뮬레이션(Heuristic) · 시뮬레이션(Gurobi))의 '③ 실행'에 그림 (값은 두 페이지가 공유)
    Param("sim_minutes", "시뮬레이션 시간 (분)", 60, 5, 1440, 5, G_RUN,
          "한 번 실행에서 시뮬레이션하는 운영 시간. KPI는 워밍업 이후부터 이 시간까지로 집계합니다.",
          more="집계 구간이 길어져 KPI가 안정되고 난수 영향이 줄지만, 실행 시간이 늘어납니다.",
          less="빨리 끝나지만 KPI가 실행마다 크게 흔들릴 수 있습니다. 워밍업보다 충분히 길어야 합니다."),
    Param("warmup_minutes", "워밍업 (분)", 10, 0, 240, 5, G_RUN,
          "이 시간 이전 결과는 KPI 집계에서 뺍니다(빈 창고에서 시작하는 영향을 빼려고).",
          note=lambda v: "0 = 처음부터 집계 (빈 창고에서 시작하는 영향 포함)" if not v else None,
          more="시작 영향이 확실히 빠지지만, 같은 시뮬레이션 시간이면 집계 구간이 짧아집니다.",
          less="집계 구간이 길어지지만, 0이면 AMR이 놀고 대기 주문이 없는 시작 구간까지 KPI에 섞입니다."),
    Param("seed", "시작 시드", 42, 0, 10_000_000, 1, G_RUN,
          "주문 도착·SKU 보관 배치 등 난수의 시작값. 같은 시드면 같은 주문이 들어와, 설정만 바꾼 공정한 비교를 할 수 있습니다. "
          "반복 횟수가 n이면 시작 시드, +1, …, +(n−1)로 n번 실행합니다.",
          change="숫자 크기에는 의미가 없고, 바꾸면 다른 주문 흐름이 나옵니다. 결과가 시드마다 얼마나 흔들리는지 볼 때 바꿔 보세요."),
    # 처리 시간
    Param("robot_speed", "AMR 속도 (m/s)", 1.5, 0.1, 5.0, 0.1, G_OPS,
          "AMR이 통로를 달리는 속도. 한 칸 이동 시간 = 셀 크기 ÷ 속도이고, 가감속·회전 시간은 없습니다.",
          more="이동 시간이 줄어 같은 AMR 수로 더 많이 나르고 사이클 타임이 짧아집니다. 운반이 빨라지면 병목이 스테이션 쪽으로 옮겨 갈 수 있습니다.",
          less="운반이 느려져 AMR 가동률이 오르고, 85%를 넘으면 AMR이 병목이 됩니다."),
    Param("lift_time", "Pod 들기/내리기 시간 (s)", 2.0, 0.0, 30.0, 0.5, G_OPS,
          "AMR이 Pod를 들어 올리거나 내려놓는 데 걸리는 시간. 운반 한 번에 들기·내리기가 각각 한 번씩 듭니다.",
          note=lambda v: "0 = 시간 없이 바로 들고 내림" if not v else None,
          more="운반 한 번에 드는 고정 시간이 늘어 AMR 가동률이 오르고 사이클 타임이 길어집니다.",
          less="AMR 운반이 빨라집니다. 0이면 바로 들고 내립니다."),
    Param("pick_time", "라인당 피킹 시간 (s)", 6.0, 0.5, 120.0, 0.5, G_OPS, "작업자가 라인 하나(SKU 1개)를 Pod에서 집는 시간.",
          more="스테이션에서 Pod 한 개를 처리하는 시간이 늘어 스테이션 가동률이 오르고, 85%를 넘으면 스테이션이 병목이 됩니다. 줄 서서 기다리는 AMR도 늘어납니다.",
          less="스테이션 처리 능력이 커져 병목이 AMR 쪽으로 옮겨 갈 수 있습니다."),
    Param("handling_time", "Pod 도착·이탈 처리 시간 (s)", 4.0, 0.0, 60.0, 0.5, G_OPS,
          "Pod가 스테이션에 들어오고 나가는 데 드는 고정 시간(라인 수와 관계없이 Pod마다 한 번).",
          note=lambda v: "0 = 도착·이탈에 시간이 들지 않음" if not v else None,
          more="Pod 방문마다 드는 고정 시간이 늘어, Pod 한 번에 라인을 많이 처리하는 정책(최대 커버 등)의 이점이 커집니다. 스테이션 가동률도 오릅니다.",
          less="Pod를 자주 바꿔도 손해가 적어집니다. 0이면 도착·이탈에 시간이 들지 않습니다."),
    # 정책 세부 설정: 특정 정책을 골랐을 때만 쓰는 값 (시뮬레이션 탭에서 그 정책 카드 안에 표시)
    Param("release_interval", "주문 릴리즈 간격(초)", 60.0, 5.0, 3600.0, 5.0, G_POL,
          "주문 릴리즈 정책이 '일정 주기 묶음'일 때, 대기열에 쌓인 주문을 스테이션에 넘기는 간격.", used_by=("order_release", "periodic"),
          note=lambda v: f"{v:g}초마다 쌓인 주문을 한꺼번에 스테이션에 넘김",
          more="한 번에 넘기는 주문이 많아져 같은 Pod로 처리할 라인을 모으기 쉬워지지만, 주문이 대기열에서 기다리는 시간만큼 사이클 타임이 길어집니다.",
          less="즉시 릴리즈에 가까워져 대기 시간은 줄지만, 묶는 효과가 약해집니다."),
    Param("max_station_visits", "Pod당 최대 스테이션 방문 수", 3, 1, 10, 1, G_POL,
          "다중 스테이션 방문 정책이 '다른 스테이션 경유'일 때, 한 번 들어 올린 Pod가 반납 전까지 들를 수 있는 스테이션 수.",
          used_by=("multi_station", "next_station"),
          note=lambda v: "1 = 한 스테이션만 들르고 반납" if v == 1 else f"반납 전 최대 {v}곳까지 들름",
          more="Pod 하나로 여러 스테이션의 라인을 처리해 반납·재운반이 줄지만, Pod를 오래 붙잡아 다른 주문이 그 Pod를 기다릴 수 있습니다.",
          less="들르는 곳이 줄어 Pod가 빨리 돌아옵니다. 1이면 한 스테이션만 들르고 바로 반납('바로 반납'과 같음)."),
    # 솔버 설정: Gurobi 정책을 골랐을 때만 화면에 보임
    Param("solver_time_limit", "시간 제한 (초)", 2.0, 0.1, 60.0, 0.5, G_SOLVER,
          "결정 시점마다 Gurobi가 한 번 풀 때 쓸 수 있는 최대 시간. 넘기면 그때까지 찾은 가장 좋은 해를 씁니다. "
          "계산 시간은 시뮬레이션 시계에 반영되지 않습니다(AMR이 계산을 기다리지 않음).",
          note="결정 시점 1회당 최대 시간",
          more="큰 모델에서도 최적해를 찾을 가능성이 커지지만, 실제 실행 시간(솔버 비용)이 늘어납니다.",
          less="빨리 끝나지만 최적이 아닌 해를 쓰는 결정 시점이 늘어날 수 있습니다(결과의 '시간 제한 도달 비율')."),
    Param("solver_mip_gap", "MIP gap (%)", 0.0, 0.0, 50.0, 0.5, G_SOLVER,
          "최적해와 이 비율 이내로 가까워지면 멈춥니다. 0이면 최적임을 증명할 때까지(시간 제한 안에서) 풉니다.",
          note=lambda v: "0 = 최적 증명까지 (시간 제한 안에서)" if not v else f"최적해와 {v:g}% 이내면 멈춤",
          more="더 일찍 멈춰 계산이 빨라지지만, 해의 품질이 그만큼 떨어질 수 있습니다.",
          less="해 품질은 좋아지지만 계산 시간이 늘어납니다."),
    Param("reopt_interval", "재최적화 주기 (초)", 0.0, 0.0, 600.0, 5.0, G_SOLVER,
          "0이면 일이 생길 때마다(유휴 AMR·새 라인 발생) 바로 풉니다. 0보다 크면 운반 작업 결정(Pod 선택·로봇 배정)을 "
          "이 간격마다 모아서 한 번에 풉니다. 그 사이 생긴 유휴 AMR은 다음 주기까지 기다립니다.",
          note=lambda v: "0 = 이벤트 발생 시에만 재최적화 (유휴 AMR·새 라인)" if not v
          else f"{v:g}초마다 모아서 재최적화 (그 사이 유휴 AMR은 대기)",
          more="결정을 모아서 풀어 솔버 호출이 줄고 한 번에 더 넓게 최적화하지만, 그 사이 유휴 AMR이 기다려 사이클 타임이 길어질 수 있습니다.",
          less="일이 생기는 즉시 풀어 대기가 없지만 솔버 호출이 많아집니다. 0이면 이벤트가 생길 때마다 풉니다."),
]


# 시뮬레이션 탭 ① 처리 시간의 소제목
_SECTIONS = {"robot_speed": "AMR 이동", "lift_time": "AMR 이동", "pick_time": "스테이션 작업", "handling_time": "스테이션 작업"}
_WIDGETS = {}
for _p in PARAMS:
    _p.section = _p.section or _SECTIONS.get(_p.key, "")
    _p.widget = _p.widget or _WIDGETS.get(_p.key, "")

DECISIONS = {
    "storage_assignment": Decision("storage_assignment", "SKU 보관 배치",
                                   "어떤 SKU를 어느 pod의 빈에 넣을지 (레이아웃 생성 시 1회 결정)", group=G_EQUIP, section="Pod·SKU",
                                   scope="레이아웃을 만들 때 한 번 정하고, 두 시뮬레이션 페이지가 같은 배치를 씁니다. "
                                         "Pod 색(수요 합)도 이 배치에 따라 달라집니다."),
    "order_release": Decision("order_release", "주문 릴리즈",
                              "대기열(backlog)에서 언제, 어떤 주문을 몇 개 꺼내 스테이션에 넘길지", stage="① 주문이 들어올 때"),
    "order_assignment": Decision("order_assignment", "주문 → 스테이션 배정",
                                 "꺼낸 주문을 어느 워크스테이션에 열지", stage="① 주문이 들어올 때"),
    "pod_selection": Decision("pod_selection", "Pod 선택",
                              "주문 라인을 어느 pod에서 집을지 (어떤 pod를 어느 스테이션으로 가져갈지)", stage="② 운반 작업을 만들 때"),
    "robot_assignment": Decision("robot_assignment", "로봇 배정",
                                 "선택된 pod 운반 작업을 어느 유휴 AMR에게 맡길지", stage="② 운반 작업을 만들 때"),
    "path_planning": Decision("path_planning", "경로 탐색·충돌 회피",
                              "AMR이 어느 길로 갈지, 다른 AMR과 부딪히지 않게 어떻게 피할지 (교착 처리 포함)", stage="③ AMR이 이동할 때"),
    "pod_sequencing": Decision("pod_sequencing", "Pod 시퀀싱",
                               "스테이션 앞에 줄 선 pod 중 어느 것을 먼저 피킹할지", stage="④ 스테이션에서"),
    "multi_station": Decision("multi_station", "다중 스테이션 방문",
                              "피킹이 끝난 pod를 바로 반납할지, 다른 스테이션에 들렀다 반납할지", stage="④ 스테이션에서"),
    "pod_return": Decision("pod_return", "Pod 반납 위치",
                           "피킹이 끝난 pod를 어느 보관 위치에 내려놓을지", stage="⑤ Pod를 돌려놓을 때"),
}

def order_preview(p: dict, layout) -> dict:
    """③ 주문 프로필 미리보기: 지금 설정값만으로 하는 단순 계산 (시뮬레이션 결과 아님)."""
    rate, lines, ns = float(p["orders_per_hour"]), float(p["mean_lines"]), max(1, int(p["n_stations"]))
    total = rate * lines
    d = np.sort(np.asarray(layout.demand, dtype=float))[::-1]
    k = max(1, int(round(len(d) * 0.2)))
    top = d[:k].sum() * 100
    wave = (f" · 웨이브 {p['wave_minutes']:g}분마다 약 {rate * float(p['wave_minutes']) / 60:,.0f}건씩 한꺼번에 도착"
            if p.get("arrival_mode") == "wave" else "")
    return {
        "title": "주문 미리보기",
        "items": [
            ("예상 라인 수/시간", f"{total:,.0f}",
             f"시간당 주문량 × 주문당 평균 라인 수 = {rate:,.0f} × {lines:g} = {total:,.0f}. "
             "최대 라인 수에서 잘리는 주문이 있으면 실제는 조금 적습니다." + wave),
            ("워크스테이션 1개당 라인 수/시간", f"{total / ns:,.0f}",
             f"예상 라인 수/시간 ÷ 워크스테이션 {ns}개 (주문이 고르게 나뉜다고 가정)."),
            ("수요 편중도", f"상위 20% SKU가 전체 수요의 {top:.0f}%",
             f"Zipf α = {p['demand_skew']:g}, SKU {len(d):,}개 중 수요 상위 {k:,}개의 수요 합. α = 0이면 20%."),
        ],
        "curve": d,
        "curve_caption": "SKU 순위별 누적 수요 (점선 = 모든 SKU 수요가 같을 때)",
        "notes": ["Pod 색은 이 수요 편중도로 정해집니다 (담긴 SKU들의 수요 합)."],
    }


RMFS = register_warehouse(WarehouseType(
    key=KEY,
    label="RMFS (Robotic Mobile Fulfillment System)",
    description="AMR이 이동식 선반(pod)을 들어 워크스테이션으로 가져오는 GTP(Goods-to-Person) 창고. Kiva/Amazon Robotics 형태.",
    params=PARAMS,
    decisions=DECISIONS,
    main_groups=[G_LAYOUT, G_EQUIP, G_ORDER],
    layout_group=G_LAYOUT,
    sim_groups=[G_OPS],
    run_group=G_RUN,
    name_parts={"params": {"n_robots": "AMR {}"}, "decisions": ["pod_selection", "robot_assignment"]},
    # 창고 설정 '예시 불러오기'. 중형 = 코드 기본값, 소형·대형은 그 절반·두세 배 규모 (SKU는 전체 빈 수 안에서)
    presets={
        "소형 예시 창고": dict(block_rows=2, block_cols=4, block_w=2, block_h=4, aisle_width=1, cell_size=1.2, empty_ratio=0.15,
                          station_layout="one", n_stations=2, station_buffer=4, station_capacity=4,
                          bins_per_pod=8, n_skus=200, n_robots=6, arrival_mode="poisson", orders_per_hour=150,
                          wave_minutes=15.0, mean_lines=2.0, max_lines=6, demand_skew=1.0),
        "중형 예시 창고": dict(block_rows=3, block_cols=8, block_w=2, block_h=5, aisle_width=1, cell_size=1.2, empty_ratio=0.15,
                          station_layout="one", n_stations=4, station_buffer=5, station_capacity=6,
                          bins_per_pod=8, n_skus=500, n_robots=15, arrival_mode="poisson", orders_per_hour=400,
                          wave_minutes=15.0, mean_lines=2.5, max_lines=8, demand_skew=1.0),
        "대형 예시 창고": dict(block_rows=4, block_cols=12, block_w=2, block_h=6, aisle_width=1, cell_size=1.2, empty_ratio=0.15,
                          station_layout="two", n_stations=8, station_buffer=5, station_capacity=6,
                          bins_per_pod=8, n_skus=2000, n_robots=40, arrival_mode="poisson", orders_per_hour=1000,
                          wave_minutes=15.0, mean_lines=2.5, max_lines=8, demand_skew=1.0),
    },
    input_checks=lambda p: ([(["mean_lines", "max_lines"],
                              f"주문당 평균 라인 수({p['mean_lines']:g})가 최대 라인 수({p['max_lines']})보다 큽니다. "
                              "최대에서 잘리므로 실제 평균은 설정보다 작아집니다.")]
                            if p.get("mean_lines", 0) > p.get("max_lines", 1e9) else []),
    previews={G_ORDER: order_preview},
    run_summary={"n_robots": "AMR {}대", "n_stations": "스테이션 {}개", "sim_minutes": "{}분", "seed": "시드 {}"},
    solver_group=G_SOLVER,
    # LLM 대화창(wsim/assistant.py)이 모델에 보여 주는 예시. 콘솔 시험 문장과 겹치지 않게 둠
    chat_examples=[
        ("블록 열 2개 추가", {"changes": [{"key": "block_cols", "op": "add", "value": 2}]}),
        ("피킹 시간을 8초로", {"changes": [{"key": "pick_time", "op": "set", "value": 8}]}),
        ("도착 방식을 포아송으로", {"changes": [{"key": "arrival_mode", "op": "set", "value": "poisson"}]}),
        ("로봇 배정은 선착순으로", {"policies": [{"decision": "robot_assignment", "policy": "fcfs"}]}),
        ("Pod당 빈 수 알려줘", {"action": "get_value", "query": "bins_per_pod"}),
        ("스테이션 좀 줄여봐", {"action": "clarify"}),
        ("헝가리안 정책 설명해줘", {}),
    ],
))
