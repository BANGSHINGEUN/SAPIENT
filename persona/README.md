# `persona/` — LLM Persona User Simulator (evaluation-only)

SAPIENT의 결정론적 oracle 유저(정답 타겟의 속성으로 수락/거절 판정)를 **LLM 기반 페르소나 시뮬레이터**로 교체하는 패키지입니다. 학습 코드는 전혀 건드리지 않으며, `evaluate_persona.py`에서만 연결됩니다.

## 핵심 계약 (Critical contract)

LLM은 **숨겨진 타겟 아이템(`target_item`)과 그 속성(`feature_groundtrue`)을 절대 보지 않습니다.** 오직 (1) 유저의 과거 이력에서 만든 페르소나 카드, (2) 대화 히스토리, (3) 렌더된 옵션 카드만 보고 판단합니다. 그래서 oracle과 정당하게 다른 결정을 내릴 수 있습니다 — 타겟이 가진 속성을 거절하거나, 타겟이 아닌 아이템을 수락할 수 있습니다.

## 모듈 구조

| 파일 | 역할 |
|------|------|
| `__init__.py` | 공개 API 노출 (`get_renderer`, `RENDERER_REGISTRY`, `LLMPersonaSimulator`) |
| `card_renderer.py` | feature/item ID → 사람이 읽는 카드(라벨/타입/메타데이터)로 변환. LLM이 보는 유일한 옵션 정보 |
| `persona_builder.py` | 유저의 과거 이력 + 초기 feature(p0)로 비공개 페르소나 카드 생성 (LLM 1회 호출) |
| `llm_persona_simulator.py` | 페르소나 + 대화 히스토리 + 카드로 accept/reject/uncertain 판정 (ask/rec/large) |
| `llm_client.py` | OpenAI Chat Completions JSON 클라이언트 (재시도 + None fallback) |

## 데이터 흐름

```
[에피소드 시작: env.reset]
  └─ simulator.ensure_persona(kg, user_id, p0)
        └─ persona_builder.build_persona_card(...)
              입력: 과거 interact 이력 집계(category/price/stars) + p0   (타겟 ❌)
              출력: {persona_summary, current_situation, must_haves,
                     soft_preferences, deal_breakers, flexibility, strictness}
              방식: 결정론적 뼈대 + LLM이 상황/deal-breaker 생성 후 병합
                   (strictness/flexibility는 이력에서 결정론적으로 산출 — LLM이 덮어쓰지 않음)
        └─ strictness → 수락 임계값(rec_accept_utility, feature_accept_min)으로 변환

[매 턴: env.step → user_sim.respond_*]
  ┌ ② 대분류 질문 → respond_ask_large(large_id, member_ids)
  │     large 카테고리 이름(large_label) + member 라벨 + 페르소나 → LLM → {accepted: bool}
  ├ ③ 속성 질문   → respond_ask(asked_feature_ids)
  │     feature_card + 페르소나 → LLM(판정) → accept(score≥feature_accept_min)/reject/uncertain
  │     → 확정 결정+reason 근거 2차 LLM 호출로 전반 총평 utterance (결과와 항상 일치)
  └ ④ 추천        → respond_rec(item_ids)
        item_card + 페르소나 → LLM(판정) → utility≥rec_accept_utility면 top-1 accept
        (두 임계값 모두 persona strictness에서 결정)
        → 확정 결정+reason 근거 2차 LLM 호출로 전반 총평 utterance
        ※ turn당 LLM 호출 = 판정 1 + 총평 1 = 2회

[KG ↔ 자연어 다리]
  agent가 고른 KG feature/item id → card_renderer로 라벨화 → LLM 판단
  → 결과를 다시 asked한 KG id 기준으로 환원 → env가 id로 평소처럼 처리
```

## 각 모듈 상세

### `card_renderer.py`
- `YelpCardRenderer`: `second-layer_oringinal_tag_map.json`(feature id↔라벨), `first-layer_merged_tag_map.json`(large feature id↔카테고리명), `item_dict-original_tag.json`(item→feature_index)을 로드
- 라벨을 타입별로 분해: `category_*`, `city_*`, `star_*`, `price_*`
- `feature_card(id)` → `{id, label, type}`, `item_card(id)` → `{id, attributes, city, stars, price}`
- `label(small_id)` → small feature 라벨, `large_label(large_id)` → 대분류 이름(예: `price`→"price level", `Nightlife`; first-layer 부모가 없는 catch-all id는 "other / miscellaneous categories")
- `RENDERER_REGISTRY`로 데이터셋별 등록 (현재 `YELP_STAR`만 구현)

### `persona_builder.py`
- `_aggregate_history`: 유저 과거 방문 음식점들의 속성을 카운트 → top 카테고리(top_k=8)/최빈 가격/최빈 별점 + 카운터 원본
- `_compute_strictness`: 이력의 **취향 일관성**으로 strictness를 결정론적으로 산출(유저마다 다름, `[0.3, 0.9]`).
  - price 최빈 점유율(가중 0.45) + stars 최빈 점유율(0.30) + 카테고리 집중도(`1 - 정규엔트로피`, 0.25)
  - 일관된 취향일수록(같은 가격대·별점·소수 카테고리에 집중) 까다로움 ↑
- `_flexibility_from_strictness`: strictness에서 flexibility 파생(`≥0.7→low`, `0.5~0.7→medium`, `<0.5→high`)
- `build_persona_card`: 결정론적 뼈대(must_haves=[p0, price], soft=top_cats, **strictness/flexibility=이력 산출값**) 생성 후, client 있으면 LLM이 persona_summary/current_situation/deal_breakers 등 생성하여 병합. **strictness/flexibility는 LLM이 덮어쓰지 않음**(결정론 유지, 프롬프트에서도 요청하지 않음)
- 안전장치: `user_id` 고정, `p0`는 항상 must_have로 강제, 타입 검사 통과한 key만 덮어씀, 파싱 실패 시 결정론적 버전 반환

### `llm_persona_simulator.py`
- `LLMPersonaSimulator(renderer, client, rec_accept_utility=7, persona_top_k=8)`
- `ensure_persona`: 에피소드마다 페르소나 빌드 + 대화 히스토리 초기화. **persona strictness `s`로 수락 임계값을 유도**:
  - `rec_accept_utility = clamp(5.5 + 3·s, 5.0, 9.5)` — strict할수록 추천을 더 높은 utility에서만 수락
  - `feature_accept_min = 2 if s≥0.7 else 1` — strict한 유저는 강한 선호(score 2)만 수락
  - (persona를 직접 세팅하고 `ensure_persona`를 거치지 않으면 생성자 기본값 `7`/`1` 유지)
- `respond_ask`: score가 숫자면 score로만 판정(`≥feature_accept_min→accept` / `≤-1→reject` / 그 외→uncertain), score 없으면 stance로 폴백. 결과를 KG feature id로 반환
- `respond_rec`: decision=accept & utility≥`rec_accept_utility`인 것 중 최고 1개만 accept (top-1 슬레이트). `[rec] offered` 로그는 아이템마다 한 줄로 출력
- **utterance는 독립 필드가 아니라 결정 이후 생성**: 1차 호출은 per-item/per-feature `decision/score + reason`만
  받는다(스키마에서 top-level `utterance` 제거). accepted/rejected를 **확정한 뒤**, 그 확정 결과 + 모든 항목의
  `reason`을 입력으로 **2차 LLM 호출**(`_overall_utterance`, `SUMMARY_SYSTEM`)을 돌려 슬레이트 전체를 아우르는
  **한 문장 전반 총평**을 만든다. 확정된 결정을 근거로 받으므로 `[rec]/[ask] persona`가 accept/reject 결과와
  **절대 모순되지 않으면서**, 한 대상만이 아니라 전체를 자연스럽게 평한다. 2차 호출 실패/빈 응답 시에는
  결정론적 단일 reason 문장으로 폴백. (과거엔 별도 utterance 필드라 "다 거절"이라 말하며 한 개를 수락하는
  모순이 가능했음 → turn당 LLM 호출은 판정 1 + 총평 1 = 2회)
- `respond_ask_large`: 대분류 방향에 관심 있는지 accept/reject. 프롬프트에 카테고리 이름(`large_label`)을 명시하고 member는 예시로 전달. 로그는 카테고리 이름만 출력
- `_strictness_text`: strictness 가이드 한 줄을 ask/rec 프롬프트에 주입(소프트 보정; 결정적 게이트는 위 임계값)
- 모든 SYSTEM 프롬프트에 "타겟 oracle 아님" 분리 지시(`_SEPARATING`) 포함

### `llm_client.py`
- `OpenAIJSONClient(model="gpt-4o-mini", temperature=0.7, max_retries=3)`
- `response_format={"type": "json_object"}`로 JSON 강제 + system/user 분리
- 실패 시 지수 백오프 재시도, 최종 실패 시 None 반환 → 호출부에서 uncertain fallback
- `OPENAI_API_KEY`를 환경/`.env`에서 로드

## 모듈별 간단 예시

### `card_renderer.py` — ID를 사람이 읽는 카드로
```python
r = get_renderer("YELP_STAR", data_dir)

r.feature_card(223)   # {"id": 223, "label": "Tours",        "type": "category"}
r.feature_card(220)   # {"id": 220, "label": "price level 2","type": "price"}
r.feature_card(217)   # {"id": 217, "label": "4 stars",      "type": "stars"}
r.label(223)          # "Tours"
r.large_label(28)     # "price level"   (대분류/first-layer 카테고리명)
r.large_label(0)      # "Nightlife"

r.item_card(0)
# {"id": 0, "attributes": ["Tours", "Hotels & Travel"],
#  "city": "city 0", "stars": "4 stars", "price": "price level 2"}
```

### `persona_builder.py` — 이력 + p0 → 페르소나 카드
```python
# 입력: user_id=7, p0=223("Tours")  (타겟은 안 봄)
persona = build_persona_card(kg, user_id=7, p0_feature_id=223,
                             renderer=r, client=client)

# 출력 예:
# {
#   "user_id": 7,
#   "persona_summary": "This user usually likes Tours, Hotels & Travel, "
#                      "Coffee & Tea, typically at price level 2.",
#   "current_situation": "Wants a relaxed afternoon tour, not too pricey.",
#   "must_haves": ["Tours", "price level 2"],
#   "soft_preferences": ["Hotels & Travel", "Coffee & Tea", ...],
#   "deal_breakers": ["nothing too far from downtown", "no late-night spots"],
#   "flexibility": "medium",   # strictness에서 파생
#   "strictness": 0.62         # 이력 일관성에서 산출 (유저마다 다름)
# }
```

### `llm_persona_simulator.py` — 질문/추천에 응답
```python
sim = LLMPersonaSimulator(r, client)
sim.ensure_persona(kg, user_id=7, p0_feature_id=223)   # 에피소드 시작 시

# ③ 속성 질문: agent가 [223(Tours), 220(price 2)]를 물음
sim.respond_ask([223, 220])
# {"utterance": "Tours sound good but I'd rather keep it affordable.",  # 전반 총평(2차 호출)
#  "accepted_ids": [223], "rejected_ids": [220], "uncertain_ids": []}

# ④ 추천: agent가 음식점 10개 추천 (여기선 2개 예시)
sim.respond_rec([4001, 5220])
# {"utterance": "Only the first one fits; the rest miss what I want.",  # 전반 총평(2차 호출)
#  "accepted_ids": [4001], "rejected_ids": [5220]}   # utility 최고 1개만 accept
#  → utterance는 확정된 accepted/rejected를 근거로 한 2차 호출 결과라 항상 일치

# ② 대분류 질문: "이 큰 카테고리 방향 관심 있어요?"
sim.respond_ask_large(large_feature_id=28, member_feature_ids=[220, 221])
# 프롬프트엔 "price level"(large_label) + 멤버 예시 전달
# 로그:  [ask_large] price level -> accept
# {"accepted": True}
```

### `llm_client.py` — JSON 강제 LLM 호출
```python
client = OpenAIJSONClient(model="gpt-4o-mini", temperature=0)

client.complete_json(
    system_prompt="Return JSON only.",
    user_prompt='Give {"mood": string} for a rainy afternoon.',
)
# {"mood": "cozy"}        # 실패 시 3회 재시도 후 None
```

## 사용 예

```python
from persona import get_renderer, LLMPersonaSimulator
from persona.llm_client import OpenAIJSONClient

renderer = get_renderer("YELP_STAR", data_dir)
client = OpenAIJSONClient(model="gpt-4o-mini", temperature=0)  # 재현성 원하면 0
sim = LLMPersonaSimulator(renderer, client)

# env에 주입 (RL/env_llm_persona.py)
env = LLMPersonaRecommendEnv(kg, dataset, ..., user_sim=sim)
```

## 관련 파일 (패키지 외부)
- `RL/env_llm_persona.py`: `MultiChoiceRecommendEnv`를 상속, 수락/거절 판정만 `user_sim`에 위임
- `RL/RL_evaluate_persona.py`: persona 평가 루프 (SR@5/10/15, rule-vs-LLM divergence 메트릭)
- `evaluate_persona.py`: 진입점
- `verify_persona/`: import/렌더러/시뮬레이터/롤아웃/live LLM 검증 스크립트
