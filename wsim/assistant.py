"""로컬 LLM(Ollama) 명령 해석기: 사용자 문장 → 설정 변경 제안.

현재 화면(💬 AI 도우미)은 wsim/agent.py의 에이전트 하나만 쓴다. 에이전트의 change_settings·get_setting 도구가
이 모듈의 interpret(검사·보정), get_value_text, describe, list_models와 보정 규칙을 그대로 재사용한다.
ask_llm·system_prompt·schema는 화면에서 쓰지 않지만, 수업 자료의 '1단계: 명령 해석기' 단독 실행 예시로 남겨 둔다.

흐름
1. `ask_llm`  : 문장을 Ollama에 보내 JSON 명령을 받는다 (값은 계산하지 않고 key·op·value만).
2. `interpret`: 코드가 명령을 검사·보정해 '변경 제안'을 만든다.
   - 증감(add)은 코드가 계산, 범위·선택지·정책 이름 검사, 현재 값과 같으면 뺌
   - 작은 모델이 자주 틀리는 부분을 문장 규칙으로 보정
     · "1000건으로 올려"처럼 '…로'가 붙은 숫자는 목표값, "3대 더"처럼 '더/추가/빼'가 붙은 숫자는 증감
     · 숫자 없이 "많이/좀" → 값을 지어내지 않고 되묻기
     · 선택지 이름(예: 웨이브, 사방)이 문장에 있는데 빠졌으면 보완
     · 정책 이름의 낱말이 문장에 하나도 없으면 그 정책 변경은 뺌
3. 화면은 제안을 보여 주고 사용자가 '적용'을 눌러야 바꾼다. 이 모듈은 아무것도 직접 바꾸지 않는다.

창고 타입과 무관하게 레지스트리(Param, Decision)만 읽는다. 예시 문장은 WarehouseType.chat_examples.
환경변수: WSIM_OLLAMA_URL (기본 http://127.0.0.1:11434), WSIM_LLM_MODEL (기본 qwen3:4b)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT_URL = os.environ.get("WSIM_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("WSIM_LLM_MODEL", "qwen3:4b")
ACTIONS = ["none", "run", "get_value", "get_kpi", "clarify"]

_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_UNIT = r"\s*[^\s\d,.로으]{0,4}\s*"
_TARGET_RE = re.compile(_NUM + _UNIT + r"(?:으로|로)(?!봇)")
_DELTA_RE = re.compile(_NUM + _UNIT + r"(?:더|추가|증가|감소|늘|줄|빼|올리|내리)")
_DOWN_RE = re.compile(r"빼|줄|감소|내리|내려|낮")
_KOR_NUM = re.compile(r"(?<![가-힣])(한|하나|두|둘|세|셋|네|넷|다섯|여섯|일곱|여덟|아홉|열|스무|스물|서른|마흔|쉰|절반)"
                      r"(?=\s*(?:대|개|명|칸|분|초|시간|배|$|\s|로|으로|만큼))")
_VAGUE = ("좀", "조금", "많이", "적당히", "약간", "살짝", "꽤", "대폭", "넉넉히", "여유 있게")
_PARTICLE = re.compile(r"(에서|으로|로|에|은|는|이|가|을|를|의|과|와)$")


# ----------------------------------------------------------------------------- Ollama 호출
def list_models(url: str = DEFAULT_URL, timeout: float = 2.0) -> list[str] | None:
    """설치된 모델 이름 목록. Ollama에 연결할 수 없으면 None."""
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def system_prompt(wt, params: dict, policies: dict) -> str:
    rows = []
    for p in wt.params:
        extra = f" 선택지 {p.options}" if p.options else f" 범위 {_fmt(p.min)}~{_fmt(p.max)}"
        rows.append(f"- {p.key}: {p.label} (현재 {_fmt(params.get(p.key, p.default))},{extra})")
    decs = []
    for dk, d in wt.decisions.items():
        opts = ", ".join(f"{n}={q.label}" for n, q in d.policies.items())
        decs.append(f"- {dk}: {d.label} (현재 {policies.get(dk, d.default)}) 선택지: {opts}")
    ex = "\n".join(f"입력: {t} → {json.dumps(dict(dict(changes=[], policies=[], action='none', query=''), **o), ensure_ascii=False)}"
                   for t, o in getattr(wt, "chat_examples", []))
    return f"""너는 창고 시뮬레이션 콘솔의 명령 해석기다. 사용자 문장을 JSON 명령으로만 바꾼다. 직접 계산하지 않는다.
규칙
- 값을 정해서 말하면 op="set", value=그 값. "3대 더 늘려", "2개 줄여"처럼 증감이면 op="add", value=증감량(줄이면 음수).
- "1000건으로 올려", "3으로 줄여"처럼 숫자 뒤에 '로/으로'가 붙으면 그 숫자가 목표값이므로 op="set".
- 비율 파라미터는 소수로 쓴다 (20% → 0.2). 시간 단위는 파라미터 단위에 맞춘다 (2시간 → 120분).
- 선택지가 있는 파라미터는 changes에 쓰고 value는 선택지의 키 문자열이다. policies에 넣지 않는다.
- 의사결정 정책을 바꾸면 policies에 decision과 policy 이름을 쓴다.
- action: 시뮬레이션 실행 요청이면 "run", 현재 설정값을 물으면 "get_value"(query에 key나 decision 이름), 결과 KPI를 물으면 "get_kpi",
  수량이나 대상이 불분명하면 "clarify"(값을 지어내지 말고 changes를 비운다), 콘솔과 무관하면 "none", 변경만 있으면 "none".
- 범위 밖 값이어도 사용자가 말한 값을 그대로 쓴다. 검사는 콘솔이 한다.
- 사용자가 말하지 않은 항목은 절대 넣지 않는다. 대부분 policies는 빈 배열이고, 정책을 바꾸라고 할 때만 그 하나만 쓴다.
- "실행", "돌려"라는 말이 없으면 action을 "run"으로 하지 않는다.
- "좀", "많이", "적당히"처럼 수량이 없으면 값을 지어내지 말고 action="clarify", changes=[].

예시
{ex}

파라미터
{chr(10).join(rows)}

의사결정 정책
{chr(10).join(decs)}
"""


def schema(wt) -> dict:
    return {
        "type": "object", "additionalProperties": False, "required": ["changes", "policies", "action", "query"],
        "properties": {
            "changes": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["key", "op", "value"],
                "properties": {"key": {"type": "string", "enum": [p.key for p in wt.params]},
                               "op": {"type": "string", "enum": ["set", "add"]},
                               "value": {"type": ["number", "string"]}}}},
            "policies": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["decision", "policy"],
                "properties": {"decision": {"type": "string", "enum": list(wt.decisions)},
                               "policy": {"type": "string"}}}},
            "action": {"type": "string", "enum": ACTIONS},
            "query": {"type": "string"},
        },
    }


def ask_llm(wt, text: str, params: dict, policies: dict, model: str = DEFAULT_MODEL,
            url: str = DEFAULT_URL, timeout: float = 180.0) -> tuple[dict, float]:
    """문장을 Ollama에 보내 JSON 명령과 걸린 시간(초)을 돌려준다. 생각(think) 모드는 끈다(이 PC에서 30초~수 분)."""
    body = {"model": model, "stream": False, "think": False, "format": schema(wt), "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 800},
            "messages": [{"role": "system", "content": system_prompt(wt, params, policies)},
                         {"role": "user", "content": text}]}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"Ollama 오류 ({e.code}): {detail}") from e
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"Ollama({url})에 연결할 수 없습니다: {e}") from e
    try:
        out = json.loads(res["message"]["content"])
    except (KeyError, ValueError) as e:
        raise RuntimeError("모델 응답을 JSON으로 읽을 수 없습니다.") from e
    return out, time.time() - t


# ----------------------------------------------------------------------------- 검사·보정
def _numbers(rx, text):
    out = []
    for m in rx.finditer(text):
        try:
            out.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return out


def _close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _variants(p, v):
    """문장 속 숫자와 비교할 값들 (%·시간 단위 환산 포함)."""
    vs = {abs(v)}
    if p.max is not None and p.max <= 1:
        vs.add(abs(v) * 100)
    vs.update({abs(v) / 60, abs(v) * 60})
    return vs


def _has_number(text):
    """수량이 문장에 있는지. 숫자가 없고 '좀/많이' 같은 말만 있으면 False."""
    if re.search(r"\d", text):
        return True
    return bool(_KOR_NUM.search(text)) and not any(w in text for w in _VAGUE)


def _core(label: str) -> str:
    return label.split(" (")[0].split("(")[0].strip()


def _tokens(label: str, name: str) -> set[str]:
    toks = {_PARTICLE.sub("", t) for t in re.split(r"[\s()/,·+\-—]+", label)}   # '스테이션에서' → '스테이션'
    toks = {t for t in toks if len(t) >= 2}
    toks.add(name)
    return {t.lower() for t in toks}


def describe(wt, kind: str, key: str, value) -> str:
    """화면 표시용 값 이름."""
    if kind == "policy":
        pol = wt.decisions[key].policies.get(value)
        return pol.label if pol else str(value)
    p = next(p for p in wt.params if p.key == key)
    if p.options:
        return p.options.get(value, str(value))
    return _fmt(value)


def interpret(wt, text: str, out: dict, params: dict, policies: dict,
              allowed_policies: dict | None = None) -> dict:
    """LLM 명령(out)을 검사·보정해 변경 제안을 만든다.

    반환: {"changes": [{"kind": "param"|"policy", "key", "label", "old", "new", "note"}],
           "action", "query", "notes": [사용자에게 보일 안내]}
    allowed_policies: {decision: [쓸 수 있는 정책 이름]} (Gurobi가 없으면 Gurobi 정책 제외)
    """
    P = {p.key: p for p in wt.params}
    low = text.lower()
    action = out.get("action") if out.get("action") in ACTIONS else "none"
    query = str(out.get("query") or "")
    notes: list[str] = []
    targets, deltas = _numbers(_TARGET_RE, text), _numbers(_DELTA_RE, text)
    numbered = _has_number(text)

    new_params: dict = {}
    notes_by_key: dict = {}
    rejected_nums: set = set()
    for ch in out.get("changes") or []:
        p = P.get(ch.get("key"))
        if p is None:
            notes.append(f"알 수 없는 항목 '{ch.get('key')}'은(는) 뺐습니다.")
            continue
        v, op = ch.get("value"), ch.get("op")
        if p.options:
            if isinstance(v, str) and v in p.options:
                new_params[p.key] = v
            else:
                notes.append(f"'{p.label}'의 선택지에 '{v}'이(가) 없어 뺐습니다.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            notes.append(f"'{p.label}' 값 '{v}'을(를) 숫자로 읽을 수 없어 뺐습니다.")
            continue
        if not numbered:
            notes.append(f"'{p.label}'을(를) 얼마로 바꿀지 문장에 숫자가 없어 적용하지 않았습니다.")
            action = "clarify"
            continue
        note = ""
        vs = _variants(p, v)
        in_t = any(_close(a, b) for a in vs for b in targets)
        in_d = any(_close(a, b) for a in vs for b in deltas)
        if op == "add" and in_t and not in_d:
            op, v, note = "set", abs(v), "숫자 뒤 '로'를 보고 목표값으로 해석"
        elif op == "set" and in_d and not in_t:
            op, v = "add", (-abs(v) if _DOWN_RE.search(text) else abs(v))
            note = "'더/추가/빼'를 보고 증감으로 해석"
        elif op == "add":
            note = f"현재 값에서 {'+' if v >= 0 else ''}{_fmt(v if p.is_float else int(v))}"
        base = new_params.get(p.key, params.get(p.key, p.default))
        nv = base + v if op == "add" else v
        if not (p.min <= nv <= p.max):
            rejected_nums |= _variants(p, v)
            notes.append(f"'{p.label}' {_fmt(nv)}은(는) 허용 범위({_fmt(p.min)}~{_fmt(p.max)}) 밖이라 적용하지 않았습니다.")
            continue
        new_params[p.key] = float(nv) if p.is_float else int(round(nv))
        if note:
            notes_by_key[p.key] = note

    # 선택지 이름(예: 웨이브, 사방)이 문장에 있는데 빠진 선택형 파라미터 보완. 여러 파라미터에 같은 이름이면 건너뜀
    owners: dict[str, set] = {}
    for p in wt.params:
        for val, lab in (p.options or {}).items():
            c = _core(lab).lower()
            if len(c) >= 2:
                owners.setdefault(c, set()).add((p.key, val))
    for c, own in owners.items():
        keys = {k for k, _ in own}
        if c in low and len(keys) == 1:
            k, val = next(iter(own))
            if k not in new_params and params.get(k) != val:
                new_params[k] = val
                notes_by_key[k] = "문장의 선택지 이름으로 보완"

    new_pols: dict = {}
    for q in out.get("policies") or []:
        dk, name = q.get("decision"), q.get("policy")
        dec = wt.decisions.get(dk)
        if dec is None or name not in dec.policies:
            if not any(name in (p.options or {}) for p in wt.params):   # 선택지 값을 정책으로 잘못 넣은 경우는 조용히 뺌
                notes.append(f"정책 '{name}'을(를) 찾을 수 없어 뺐습니다.")
            continue
        if allowed_policies is not None and name not in allowed_policies.get(dk, []):
            notes.append(f"'{dec.policies[name].label}'은(는) 지금 쓸 수 없어(Gurobi 없음) 뺐습니다.")
            continue
        if not any(t in low for t in _tokens(dec.policies[name].label, name)):
            notes.append(f"문장에 '{dec.policies[name].label}' 정책을 가리키는 말이 없어 그 변경은 뺐습니다.")
            continue
        new_pols[dk] = name

    changes = []
    for k, v in new_params.items():
        old = params.get(k, P[k].default)
        if v != old:
            changes.append({"kind": "param", "key": k, "label": P[k].label, "old": old, "new": v,
                            "note": notes_by_key.get(k, "")})
    for dk, name in new_pols.items():
        old = policies.get(dk, wt.decisions[dk].default)
        if name != old:
            changes.append({"kind": "policy", "key": dk, "label": wt.decisions[dk].label, "old": old, "new": name,
                            "note": ""})
        else:
            notes.append(f"'{wt.decisions[dk].label}'은(는) 이미 '{wt.decisions[dk].policies[name].label}'입니다.")

    # 문장 속 숫자가 어느 변경에도 쓰이지 않았으면 알림 (모델이 항목을 빠뜨린 경우)
    used = set(rejected_nums)
    for c in changes:
        if c["kind"] == "param" and not P[c["key"]].options:
            for x in (c["new"], c["new"] - c["old"]):
                used |= _variants(P[c["key"]], float(x))
    if action not in ("get_value", "get_kpi"):
        for x in dict.fromkeys(_numbers(re.compile(_NUM), text)):
            if not any(_close(x, u) for u in used):
                notes.append(f"문장의 숫자 {_fmt(x)}이(가) 어느 변경에도 반영되지 않았습니다. 빠진 항목이 없는지 확인해 주세요.")

    if action == "clarify" and changes:
        action = "none"
    return {"changes": changes, "action": action, "query": query, "notes": notes}


def get_value_text(wt, query: str, params: dict, policies: dict) -> str | None:
    """'현재 값' 질문에 대한 답. query는 파라미터 key, 의사결정 key 또는 이름 일부."""
    q = (query or "").strip().lower()
    if not q:
        return None
    for p in wt.params:
        if q == p.key.lower() or q in p.label.lower():
            return f"{p.label}: **{describe(wt, 'param', p.key, params.get(p.key, p.default))}**"
    for dk, d in wt.decisions.items():
        if q == dk.lower() or q in d.label.lower():
            return f"{d.label}: **{describe(wt, 'policy', dk, policies.get(dk, d.default))}**"
    return None
