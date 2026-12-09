"""[학생 실습] 나만의 휴리스틱 만들기.

1) 아래 예제처럼 함수를 만들고 @register_policy 를 붙이면 콘솔의 정책 드롭다운에 바로 나타납니다.
2) 함수가 받는 값과 돌려줄 값은 wsim/rmfs/policies.py 맨 위 설명을 참고하세요.
3) 콘솔의 '시나리오 비교' 페이지에서 기존 정책과 성능을 비교해 보세요.

과제 아이디어
- Pod 선택: "커버 라인 수 / (pod까지 거리 + 1)" 처럼 효율 점수로 고르기
- Pod 선택: 스테이션 대기열이 짧은 스테이션의 라인을 우선하기
- 로봇 배정: 거리 + 로봇이 쉰 시간을 함께 고려하기
- Pod 반납: 인기 SKU가 많은 pod만 스테이션 가까이 두기
"""
from ..registry import register_policy
from .sim import Task


@register_policy("RMFS", "pod_selection", "student_random", "[예제] 무작위 Pod",
                 "가장 오래된 라인부터, 그 SKU가 들어 있는 pod 중 하나를 무작위로 고릅니다. "
                 "my_policies.py를 고쳐 나만의 규칙을 만들어 보세요.")
def student_random_pod(sim, idle, max_tasks):
    rng = sim.__dict__.setdefault("_student_rng", __import__("random").Random(0))
    tasks, used, taken = [], set(), set()
    room = [sim.station_room(s) for s in range(sim.S)]  # 스테이션 대기 버퍼에 남은 자리
    for lid in sorted(l for s in range(sim.S) for l in sim.unclaimed[s]):
        if len(tasks) >= max_tasks:
            break
        if lid in taken or room[sim.lines[lid].station] <= 0:
            continue
        line = sim.lines[lid]
        pods = [p for p in sim.available_pods_with(line.sku) if p not in used]
        if not pods:
            continue
        p = rng.choice(pods)
        skus = sim.L.pod_skus[p]
        lines = [l for l in sim.unclaimed[line.station] if l not in taken and sim.lines[l].sku in skus]
        tasks.append(Task(p, line.station, lines))
        room[line.station] -= 1
        used.add(p)
        taken.update(lines)
    return tasks
