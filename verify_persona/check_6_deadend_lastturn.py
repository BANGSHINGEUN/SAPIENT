"""Tier 6: verify the dead-end fix and the last-turn handling on the real env.

No OpenAI, no checkpoint, no GNN agent — drives ``LLMPersonaRecommendEnv`` on CPU
with a stub simulator. Targets:

  1. ``_recommend_update`` drops a rejected item from cand_items (no re-recommend)
     and ends the episode (done=1) once the pool is empty.
  2. ``step()`` does NOT call ``_get_state()`` on a terminal step — so emptying
     cand_items can no longer crash the empty-graph sparse-tensor build.
  3. A full dead-end rollout (persona rejects every recommendation) terminates
     early instead of re-recommending the same item up to max_turn.
  4. The env terminates with ``until_T`` once ``cur_conver_step == max_turn``
     (the env-side guarantee behind the loop's ``is_last_turn`` forced-recommend).
  5. The loop-level ``is_last_turn`` wiring (force recommend on the last turn)
     is present in BOTH the train and eval loops.
"""

import contextlib
import io
import re

from _common import setup, check, summarize, StubSimulator, ScriptedPolicy


class RejectRecSimulator(StubSimulator):
    """Like StubSimulator but rejects EVERY recommendation -> forces dead-ends."""

    def respond_rec(self, item_ids):
        return {"utterance": "stub-reject", "accepted_ids": [], "rejected_ids": list(item_ids)}


def _build_env(stub):
    from RL.env_llm_persona import LLMPersonaRecommendEnv
    from utils import load_dataset, load_kg, YELP_STAR

    kg = load_kg(YELP_STAR)
    for user in kg.G["user"]:
        acc = []
        for item in kg.G["user"][user]["interact"]:
            acc.extend(kg.G["item"][item]["belong_to"])
        kg.G["user"][user]["acc"] = set(acc)
    dataset = load_dataset(YELP_STAR)
    attr_num = len(kg.G["feature"])
    env = LLMPersonaRecommendEnv(
        kg, dataset, YELP_STAR, "transe", seed=1, max_turn=15,
        cand_num=10, cand_item_num=10, attr_num=attr_num, mode="test",
        entropy_way="entropy", fm_epoch=0, user_sim=stub,
    )
    return env


def run():
    setup()
    print("[check_6] dead-end fix + last-turn handling (stub sim, no API/agent)")
    sink = io.StringIO()

    stub = RejectRecSimulator()
    with contextlib.redirect_stdout(sink):
        env = _build_env(stub)

    # ---- 1. _recommend_update: remove rejected item, end on empty pool --------
    def recommend_update_removes_and_ends():
        with contextlib.redirect_stdout(sink):
            env.reset()
        itemA, itemB = list(env.cand_items)[0], list(env.cand_items)[1]
        env.cand_items = [itemA, itemB]
        env.cand_item_score = [1.0, 0.5]

        with contextlib.redirect_stdout(sink):
            reward, done = env._recommend_update([itemA])  # persona rejects
        assert itemA not in env.cand_items, "rejected item A was NOT removed"
        assert list(env.cand_items) == [itemB], f"pool should be [B], got {env.cand_items}"
        assert done == 0, "should not end while a candidate remains"
        assert reward == env.reward_dict["rec_fail"], (
            f"non-terminal fail should give rec_fail={env.reward_dict['rec_fail']}, got {reward}")

        with contextlib.redirect_stdout(sink):
            reward, done = env._recommend_update([itemB])  # rejects last one
        assert list(env.cand_items) == [], "pool should be empty after removing B"
        assert done == 1, "episode must end (done=1) once cand_items is empty"
        # dead-end termination must be penalised like running out of turns (until_T)
        assert reward == env.reward_dict["until_T"], (
            f"dead-end end should give until_T={env.reward_dict['until_T']}, got {reward}")

    # ---- 2. step() skips _get_state on terminal (no empty-graph crash) --------
    def step_skips_get_state_when_done():
        with contextlib.redirect_stdout(sink):
            env.reset()
        itemA = list(env.cand_items)[0]
        env.cand_items = [itemA]
        env.cand_item_score = [1.0]
        env.acc_large_fea = [0]  # non-empty -> step skips the large-feature gate

        called = {"get_state": False}
        orig_get_state = env._get_state

        def boom():
            called["get_state"] = True
            raise AssertionError("_get_state() must NOT be called on a terminal step")

        env._get_state = boom
        try:
            action = env._map_to_all_id([itemA], "item")[0]
            sorted_actions = [action]
            with contextlib.redirect_stdout(sink):
                next_state, cand, aspace, reward, done = env.step(action, sorted_actions)
        finally:
            env._get_state = orig_get_state

        assert done, "recommend that empties the pool should end the episode"
        assert next_state is None, "terminal step must return next_state=None"
        assert called["get_state"] is False, "_get_state was called on a terminal step"
        assert list(env.cand_items) == [], "pool should be empty after the failed rec"

    # ---- 3. collapsed pool drains and ends early (the eval-log dead-end) ------
    def deadend_small_pool_ends_early():
        # Reproduce the eval-log dead-end: a collapsed candidate pool that the
        # persona rejects every time. With the fix the pool drains one item per
        # failed rec and the episode ends in <=3 turns; the OLD code re-recommended
        # the same item every turn up to max_turn(15).
        with contextlib.redirect_stdout(sink):
            env.reset()
        env.acc_large_fea = [0]  # skip the large-feature gate
        items = list(env.cand_items)[:3]
        env.cand_items = list(items)
        env.cand_item_score = [3.0, 2.0, 1.0]

        done = 0
        turns = 0
        while not done and turns < 15:
            turns += 1
            cur = list(env.cand_items)
            if not cur:
                break
            action = env._map_to_all_id([cur[0]], "item")[0]
            with contextlib.redirect_stdout(sink):
                _, _, _, reward, done = env.step(action, [action])
        print(f"        collapsed-pool(3 items) ended in {turns} turns (old code: 15)")
        assert done, "dead-end episode never ended"
        assert turns <= 3, f"3-item pool should drain in <=3 turns, took {turns}"
        assert list(env.cand_items) == [], "pool should be empty at episode end"
        assert env.deadend_end is True, "deadend_end flag must be set for a pool-empty end"

    # ---- 4. env terminates with until_T at max_turn --------------------------
    def env_ends_at_max_turn():
        with contextlib.redirect_stdout(sink):
            env.reset()
        env.cur_conver_step = env.max_turn  # pretend we've used every turn
        with contextlib.redirect_stdout(sink):
            next_state, cand, aspace, reward, done = env.step(0, [])
        assert done == 1, "env must end when cur_conver_step == max_turn"
        assert reward == env.reward_dict["until_T"], (
            f"max-turn reward should be until_T={env.reward_dict['until_T']}, got {reward}")
        assert next_state is None, "terminal max-turn step must return next_state=None"
        # max_turn is NOT a dead-end -> deadend_end stays False (same penalty, diff cause)
        assert env.deadend_end is False, "max_turn end must NOT be flagged as a dead-end"

    # ---- 5. is_last_turn forced-recommend wiring present in both loops --------
    def last_turn_wiring_present():
        root = setup()
        import os
        rules = [
            ("train_persona.py", os.path.join(root, "train_persona.py")),
            ("RL/RL_evaluate_persona.py", os.path.join(root, "RL", "RL_evaluate_persona.py")),
        ]
        for label, path in rules:
            src = open(path, encoding="utf-8").read()
            assert re.search(r"==\s*14", src), f"{label}: missing last-turn trigger (== 14)"
            assert "is_last_turn" in src, f"{label}: missing is_last_turn"
            # the train loop forces select_item on the last turn / no features
            if label == "train_persona.py":
                assert re.search(r"if is_last_turn or \(not cand\[0\]\)", src), \
                    f"{label}: missing forced-recommend guard"

    results = [
        ("recommend_update removes + ends", check("recommend_update", recommend_update_removes_and_ends)),
        ("step skips _get_state on done", check("step guard", step_skips_get_state_when_done)),
        ("collapsed pool drains + ends early", check("deadend small pool", deadend_small_pool_ends_early)),
        ("env ends at max_turn (until_T)", check("max_turn", env_ends_at_max_turn)),
        ("is_last_turn wiring present", check("last-turn wiring", last_turn_wiring_present)),
    ]
    return summarize(results, "check_6 dead-end + last-turn")


if __name__ == "__main__":
    import sys
    sys.exit(run())
