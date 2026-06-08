"""Tier 5: live OpenAI connectivity (opt-in). Makes ~2 real calls.

SKIPPED unless --live is passed (or run_all.py --live). Verifies the API key
works, JSON mode returns parseable output, and the simulator maps a real
response. Prints the utterances + decisions so you can eyeball realism.
"""

import argparse

from _common import setup, check, summarize, SkipCheck


def run(live=False, model="gpt-4o-mini"):
    setup()
    print(f"[check_5] live OpenAI call (live={live}, model={model})")
    from persona.card_renderer import get_renderer
    from persona.llm_persona_simulator import LLMPersonaSimulator
    from persona.llm_client import OpenAIJSONClient
    from utils import DATA_DIR, YELP_STAR

    r = get_renderer(YELP_STAR, DATA_DIR[YELP_STAR])
    box = {}

    def make_client():
        if not live:
            raise SkipCheck("pass --live to make a real OpenAI call")
        client = OpenAIJSONClient(model=model)
        sim = LLMPersonaSimulator(r, client)
        sim.persona = {
            "current_situation": "casual dinner with a friend tonight",
            "must_haves": ["Restaurants", "price level 2"],
            "soft_preferences": ["Thai or Asian food"],
            "deal_breakers": ["bar-focused place", "too noisy"],
        }
        box["sim"] = sim

    def live_ask():
        if not live:
            raise SkipCheck("pass --live to make a real OpenAI call")
        # pick a few real category feature ids to offer
        cats = [fid for fid, lab in r.id_to_label.items() if lab.startswith("category_")][:3]
        out = box["sim"].respond_ask(cats)
        assert isinstance(out["accepted_ids"], list)
        assert isinstance(out["uncertain_ids"], list)
        print(f"        ask utterance: {out['utterance']}")
        print(f"        accept={out['accepted_ids']} reject={out['rejected_ids']} "
              f"uncertain={out['uncertain_ids']}")

    def live_rec():
        if not live:
            raise SkipCheck("pass --live to make a real OpenAI call")
        items = list(r.item_features.keys())[:2]
        out = box["sim"].respond_rec(items)
        assert isinstance(out["accepted_ids"], list)
        print(f"        rec utterance: {out['utterance']}")
        print(f"        accept={out['accepted_ids']} reject={out['rejected_ids']}")

    results = [
        ("client init", check("client init", make_client)),
        ("live respond_ask", check("live respond_ask", live_ask)),
        ("live respond_rec", check("live respond_rec", live_rec)),
    ]
    return summarize(results, "check_5 live LLM")


if __name__ == "__main__":
    import sys
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    p.add_argument("--llm_model", default="gpt-4o-mini")
    a = p.parse_args()
    sys.exit(run(live=a.live, model=a.llm_model))
