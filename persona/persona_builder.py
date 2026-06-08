"""Build a private persona card from a user's *train* interaction history.

Critical contract: this function must NEVER receive the hidden target item or
its attribute set. It only sees the user's historical interactions (long-term
taste) and the episode's initial feature ``p0``. A single optional LLM call
turns the aggregated taste profile into a session intent + deal-breakers so the
simulator can reject "tag-correct" options that clash with the moment.
"""

import json
from collections import Counter

PERSONA_SYSTEM = (
    "You write a short private persona for a simulated Yelp user in a "
    "restaurant/place recommendation dialog. You are given the user's long-term "
    "taste (aggregated from past visits) and what they mentioned first this "
    "session. Invent a plausible, specific CURRENT situation and a few "
    "deal-breakers that fit a single outing. Do NOT assume any hidden target "
    "place. Keep it realistic and a little constrained. Return JSON only."
)


def _aggregate_history(kg, user_id, renderer, top_k):
    """Return (top category labels, dominant price label, dominant stars label)."""
    cat_counter = Counter()
    price_counter = Counter()
    stars_counter = Counter()
    for item in kg.G["user"][user_id]["interact"]:
        for fid in kg.G["item"][item]["belong_to"]:
            card = renderer.feature_card(fid)
            if card["type"] == "category":
                cat_counter[card["label"]] += 1
            elif card["type"] == "price":
                price_counter[card["label"]] += 1
            elif card["type"] == "stars":
                stars_counter[card["label"]] += 1
    top_cats = [c for c, _ in cat_counter.most_common(top_k)]
    price = price_counter.most_common(1)[0][0] if price_counter else None
    stars = stars_counter.most_common(1)[0][0] if stars_counter else None
    return top_cats, price, stars


def build_persona_card(kg, user_id, p0_feature_id, renderer, client=None, top_k=8):
    p0_label = renderer.label(p0_feature_id)
    top_cats, price, stars = _aggregate_history(kg, user_id, renderer, top_k)

    must_haves = [p0_label]
    if price:
        must_haves.append(price)

    # Deterministic fallback persona (used if no client or the call fails).
    persona = {
        "user_id": int(user_id),
        "persona_summary": (
            f"This user usually likes {', '.join(top_cats[:4]) or 'a variety of places'}"
            + (f", typically at {price}" if price else "")
            + "."
        ),
        "current_situation": f"Looking for a place that fits '{p0_label}' right now.",
        "must_haves": must_haves,
        "soft_preferences": top_cats,
        "deal_breakers": [],
        "flexibility": "medium",
        "strictness": 0.6,
    }

    if client is None:
        return persona

    profile = {
        "long_term_top_categories": top_cats,
        "typical_price": price,
        "typical_stars": stars,
        "mentioned_first_this_session": p0_label,
    }
    user_prompt = (
        "User taste profile:\n"
        + json.dumps(profile, ensure_ascii=False)
        + "\n\nReturn JSON with keys: persona_summary (string), current_situation "
        "(string), must_haves (array of short strings; include what was mentioned "
        "first), soft_preferences (array), deal_breakers (array of short strings "
        "describing things this user would avoid on THIS outing), flexibility "
        "(\"low\"|\"medium\"|\"high\"), strictness (number 0..1)."
    )
    out = client.complete_json(PERSONA_SYSTEM, user_prompt)
    if not isinstance(out, dict):
        return persona

    # Merge model output over the deterministic skeleton, keeping our user_id and
    # ensuring p0 stays a must-have.
    for key in ("persona_summary", "current_situation", "flexibility"):
        if isinstance(out.get(key), str):
            persona[key] = out[key]
    for key in ("must_haves", "soft_preferences", "deal_breakers"):
        if isinstance(out.get(key), list):
            persona[key] = [str(x) for x in out[key]]
    if isinstance(out.get("strictness"), (int, float)):
        persona["strictness"] = float(out["strictness"])
    if p0_label not in persona["must_haves"]:
        persona["must_haves"].insert(0, p0_label)
    return persona
