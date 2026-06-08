"""Tier 3: persona building (no target leakage) + simulator decision parsing.

No network. Builds personas from real kg history with client=None (deterministic
fallback) and drives the real LLMPersonaSimulator with a StubClient to verify the
score/utility -> accept/reject/uncertain mapping.
"""

import json
import os
import pickle

from _common import setup, check, summarize, StubClient


def run():
    setup()
    print("[check_3] persona builder & simulator parsing")
    from persona.card_renderer import get_renderer
    from persona.persona_builder import build_persona_card
    from persona.llm_persona_simulator import LLMPersonaSimulator
    from utils import DATA_DIR, TMP_DIR, YELP_STAR

    r = get_renderer(YELP_STAR, DATA_DIR[YELP_STAR])
    with open(os.path.join(TMP_DIR[YELP_STAR], "kg.pkl"), "rb") as f:
        kg = pickle.load(f)

    def persona_no_leak():
        users = [u for u in kg.G["user"] if kg.G["user"][u]["interact"]][:5]
        assert users, "no users with interactions"
        for uid in users:
            p0 = kg.G["item"][kg.G["user"][uid]["interact"][0]]["belong_to"][0]
            persona = build_persona_card(kg, uid, p0, r, client=None, top_k=8)
            assert persona["must_haves"][0] == r.label(p0), (uid, persona["must_haves"])
            assert persona["soft_preferences"], uid
            blob = json.dumps(persona, ensure_ascii=False).lower()
            assert "target" not in blob, f"persona leaks 'target' for user {uid}"
        print(f"        built {len(users)} personas, no target leakage")

    def ask_parsing():
        ask_payload = {"utterance": "ok", "feature_feedback": [
            {"id": 101, "stance": "accept", "score": 2},
            {"id": 205, "stance": "reject", "score": -2},
            {"id": 309, "stance": "uncertain", "score": 0},
        ]}
        sim = LLMPersonaSimulator(r, StubClient([ask_payload]))
        sim.persona = {"must_haves": ["x"]}
        a = sim.respond_ask([101, 205, 309, 400])  # 400 missing -> uncertain
        assert a["accepted_ids"] == [101], a
        assert a["rejected_ids"] == [205], a
        assert a["uncertain_ids"] == [309, 400], a

    def rec_parsing():
        rec_payload = {"utterance": "ok", "item_feedback": [
            {"id": 4001, "decision": "accept", "utility": 8},
            {"id": 5220, "decision": "reject", "utility": 3},
            {"id": 4002, "decision": "accept", "utility": 6},  # below threshold 7
        ]}
        sim = LLMPersonaSimulator(r, StubClient([rec_payload]), rec_accept_utility=7)
        sim.persona = {"must_haves": ["x"]}
        rec = sim.respond_rec([4001, 5220, 4002])
        assert rec["accepted_ids"] == [4001], rec        # single top-utility accept
        assert set(rec["rejected_ids"]) == {5220, 4002}, rec

    def large_parsing():
        sim = LLMPersonaSimulator(r, StubClient([{"stance": "reject"}]))
        sim.persona = {"must_haves": ["x"]}
        assert sim.respond_ask_large(7, [101, 205])["accepted"] is False

    results = [
        ("persona no leak", check("persona no leak", persona_no_leak)),
        ("respond_ask mapping", check("respond_ask mapping", ask_parsing)),
        ("respond_rec threshold", check("respond_rec threshold", rec_parsing)),
        ("respond_ask_large", check("respond_ask_large", large_parsing)),
    ]
    return summarize(results, "check_3 persona/simulator")


if __name__ == "__main__":
    import sys
    sys.exit(run())
