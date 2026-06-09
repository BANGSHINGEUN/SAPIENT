"""Build a private persona card from a user's *train* interaction history.

Critical contract: this function must NEVER receive the hidden target item or
its attribute set. It only sees the user's historical interactions (long-term
taste) and the episode's initial feature ``p0``. A single optional LLM call
turns the aggregated taste profile into a session intent + deal-breakers so the
simulator can reject "tag-correct" options that clash with the moment.
"""

import json
import math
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
    return top_cats, price, stars, cat_counter, price_counter, stars_counter


def _top_share(counter):
    """Fraction of visits in the single most-common value (None if no data)."""
    total = sum(counter.values())
    if not total:
        return None
    return counter.most_common(1)[0][1] / total


def _norm_entropy(counter):
    """Normalized Shannon entropy in [0,1]; high = diverse, low = concentrated."""
    total = sum(counter.values())
    distinct = len(counter)
    if total == 0 or distinct <= 1:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counter.values())
    return h / math.log(distinct)


def _compute_strictness(cat_counter, price_counter, stars_counter):
    """Deterministic per-user strictness in [0.3, 0.9] from taste consistency.

    A user whose past visits concentrate on the same price level / star rating /
    few categories is pickier (higher strictness); a user with diverse taste is
    more lenient. price/stars top-share are the most discriminative signals on
    YELP_STAR; category concentration uses 1 - normalized entropy.
    """
    price_consistency = _top_share(price_counter)
    price_consistency = 0.5 if price_consistency is None else price_consistency
    stars_consistency = _top_share(stars_counter)
    stars_consistency = 0.5 if stars_consistency is None else stars_consistency
    cat_consistency = 1.0 - _norm_entropy(cat_counter)
    consistency = (
        0.45 * price_consistency + 0.30 * stars_consistency + 0.25 * cat_consistency
    )
    strictness = 0.3 + 2.0 * (consistency - 0.35)
    strictness = max(0.3, min(0.9, strictness))
    return round(strictness, 2)


def _flexibility_from_strictness(strictness):
    if strictness >= 0.7:
        return "low"
    if strictness >= 0.5:
        return "medium"
    return "high"


def build_persona_card(kg, user_id, p0_feature_id, renderer, client=None, top_k=8):
    p0_label = renderer.label(p0_feature_id)
    top_cats, price, stars, cat_counter, price_counter, stars_counter = _aggregate_history(
        kg, user_id, renderer, top_k)
    strictness = _compute_strictness(cat_counter, price_counter, stars_counter)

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
        "flexibility": _flexibility_from_strictness(strictness),
        "strictness": strictness,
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
        "describing things this user would avoid on THIS outing)."
    )
    out = client.complete_json(PERSONA_SYSTEM, user_prompt)
    if not isinstance(out, dict):
        return persona

    # Merge model output over the deterministic skeleton, keeping our user_id and
    # ensuring p0 stays a must-have. strictness/flexibility stay deterministic
    # (history-derived) and are intentionally NOT overridden by the model.
    for key in ("persona_summary", "current_situation"):
        if isinstance(out.get(key), str):
            persona[key] = out[key]
    for key in ("must_haves", "soft_preferences", "deal_breakers"):
        if isinstance(out.get(key), list):
            persona[key] = [str(x) for x in out[key]]
    if p0_label not in persona["must_haves"]:
        persona["must_haves"].insert(0, p0_label)
    return persona
