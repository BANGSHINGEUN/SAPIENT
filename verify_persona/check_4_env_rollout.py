"""Tier 4: drive LLMPersonaRecommendEnv through full episodes (no API, no agent).

This is the real "does it run on this box" test. It needs torch+dgl (the env
imports them) and the pretrained embeds (tmp/yelp_star/embeds/transe.pkl), but
NOT a checkpoint and NOT OpenAI. A StubSimulator supplies decisions and a
ScriptedPolicy supplies actions, so the copied step() body, the override wiring
(neutral handling, accept-pruning), and the divergence metrics all get exercised.
"""

import contextlib
import io
import os
import pickle

from _common import setup, check, summarize, StubSimulator, ScriptedPolicy

N_EPISODES = 5
ASK_TURNS = 6


def run():
    setup()
    print("[check_4] persona env rollout (stub simulator, no API)")
    from RL.env_llm_persona import LLMPersonaRecommendEnv
    from utils import load_dataset, load_kg, YELP_STAR

    kg = load_kg(YELP_STAR)
    # env uses kg.G['user'][uid]['acc'] (same precompute as evaluate.py)
    for user in kg.G["user"]:
        acc = []
        for item in kg.G["user"][user]["interact"]:
            acc.extend(kg.G["item"][item]["belong_to"])
        kg.G["user"][user]["acc"] = set(acc)
    dataset = load_dataset(YELP_STAR)
    attr_num = len(kg.G["feature"])

    stub = StubSimulator()
    env = LLMPersonaRecommendEnv(
        kg, dataset, YELP_STAR, "transe", seed=1, max_turn=15,
        cand_num=10, cand_item_num=10, attr_num=attr_num, mode="test",
        entropy_way="entropy", fm_epoch=0, user_sim=stub,
    )
    offset = env.user_length + env.item_length  # feature old-id -> global id

    state_box = {"neutral_tested": 0, "accept_tested": 0, "episodes_done": 0}

    def rollout():
        sink = io.StringIO()
        for _ in range(N_EPISODES):
            with contextlib.redirect_stdout(sink):
                state, cand, action_space = env.reset()
            assert env.user_sim.persona is not None, "persona not built on reset"
            p0 = env.user_sim.p0
            stub.ask_log.clear()

            policy = ScriptedPolicy(ask_turns=ASK_TURNS)
            done = 0
            guard = 0
            while not done and guard < 20:
                guard += 1
                cand_feature, cand_item = list(cand[0]), list(cand[1])
                if not cand_feature and not cand_item:
                    break
                action, sorted_actions = policy.act((cand_feature, cand_item))
                prev_cand = list(env.cand_items)
                with contextlib.redirect_stdout(sink):
                    state, cand, action_space, reward, done = env.step(action, sorted_actions)

                la = env.user_sim.last_ask
                if la is not None:
                    # neutral handling: uncertain ids leave P+ / P- and the action space
                    for f in la["uncertain"]:
                        assert f in env.user_neutral_feature, f"uncertain {f} not in neutral set"
                        g = f + offset
                        assert g not in state["cur_node"], f"uncertain {f} leaked into cur_node"
                        assert g not in state["rej_feature"], f"uncertain {f} leaked into rej_feature"
                        next_feats = [env._map_to_old_id(x) for x in cand[0]]
                        assert f not in next_feats, f"uncertain {f} re-offered as candidate"
                        state_box["neutral_tested"] += 1
                    # accept prunes candidates to items having an accepted feature
                    if la["accepted"]:
                        eligible = set()
                        for f in la["accepted"]:
                            eligible |= set(kg.G["feature"][f]["belong_to"])
                        if set(prev_cand) & eligible:
                            assert set(env.cand_items) <= eligible, "cand_items not pruned by accept"
                            state_box["accept_tested"] += 1
                    env.user_sim.last_ask = None  # consume

            # p0 was a given seed, never routed through the LLM
            for batch in stub.ask_log:
                assert p0 not in batch, f"p0 {p0} was sent through respond_ask"
            state_box["episodes_done"] += 1

        print(f"        episodes={state_box['episodes_done']}, "
              f"neutral checks={state_box['neutral_tested']}, "
              f"accept-prune checks={state_box['accept_tested']}")
        assert state_box["episodes_done"] == N_EPISODES
        assert state_box["neutral_tested"] > 0, "no uncertain feature ever exercised"
        assert state_box["accept_tested"] > 0, "no accept-prune ever exercised"

    def metrics_consistent():
        m = env.metrics
        print(f"        metrics={m}")
        assert m["feature_total"] > 0, "no feature decisions recorded"
        assert m["feature_disagree"] <= m["feature_total"]
        assert m["feature_uncertain"] <= m["feature_total"]
        assert m["rec_total"] > 0, "no recommendation decisions recorded"
        assert m["rec_disagree"] <= m["rec_total"]
        assert m["nontarget_accept"] <= m["accept_event_total"]
        assert m["target_reject"] <= m["target_present_total"]

    results = [
        ("env rollout", check("env rollout", rollout)),
        ("metrics consistent", check("metrics consistent", metrics_consistent)),
    ]
    return summarize(results, "check_4 env rollout")


if __name__ == "__main__":
    import sys
    sys.exit(run())
