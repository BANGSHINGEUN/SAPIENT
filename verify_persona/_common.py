"""Shared helpers for the persona verification harness.

Every check script imports `setup()` first so that:
  - the repo root (parent of this dir) is on sys.path  -> `import persona`, `RL.*`, `utils`
  - the cwd is the repo root  -> `utils.DATA_DIR`/`TMP_DIR` ('./data', './tmp') resolve

Nothing here touches the network or needs torch/dgl, except the stubs that are
only *used* by checks which themselves import the heavy env.
"""

import os
import sys
import traceback


class SkipCheck(Exception):
    """Raise inside a check fn to report SKIP instead of PASS/FAIL."""


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup():
    root = repo_root()
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def check(name, fn):
    """Run a single check fn; return 'PASS' | 'FAIL' | 'SKIP' and print it."""
    try:
        fn()
    except SkipCheck as e:
        print(f"  [SKIP] {name}: {e}")
        return "SKIP"
    except Exception as e:  # noqa: BLE001 - we want everything reported, not raised
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")
        traceback.print_exc()
        return "FAIL"
    print(f"  [PASS] {name}")
    return "PASS"


def summarize(results, title):
    """results: list of (name, status). Print a table; return exit code."""
    print(f"\n===== {title} =====")
    width = max((len(n) for n, _ in results), default=10)
    for name, status in results:
        print(f"  {status:4s}  {name:<{width}}")
    n_fail = sum(1 for _, s in results if s == "FAIL")
    n_skip = sum(1 for _, s in results if s == "SKIP")
    n_pass = sum(1 for _, s in results if s == "PASS")
    print(f"  -> {n_pass} pass, {n_fail} fail, {n_skip} skip")
    return 1 if n_fail else 0


# --------------------------------------------------------------------------
# Stubs used to drive the persona pipeline with no OpenAI calls.
# --------------------------------------------------------------------------
class StubClient:
    """Returns canned JSON dicts for complete_json (cycled), no network."""

    def __init__(self, payloads):
        self.payloads = payloads
        self.i = 0
        self.calls = 0

    def complete_json(self, system_prompt, user_prompt):
        self.calls += 1
        out = self.payloads[self.i % len(self.payloads)]
        self.i += 1
        return out


class StubSimulator:
    """Deterministic stand-in for LLMPersonaSimulator (same interface).

    Feature stance rule (by feature id):
        id % 5 == 0  -> uncertain
        id % 2 == 0  -> accept
        else         -> reject
    Recommendation: accept the first offered item. Large feature: always accept.

    Records every respond_ask batch and the reset p0 so tests can assert routing
    (e.g. that p0 is never sent through respond_ask).
    """

    def __init__(self):
        self.persona = None
        self.dialog_history = []
        self.p0 = None
        self.ask_log = []          # list of asked-id lists
        self.last_ask = None       # {'accepted','rejected','uncertain'} (old ids)

    def ensure_persona(self, kg, user_id, p0_feature_id):
        self.persona = {"user_id": int(user_id), "must_haves": [p0_feature_id]}
        self.dialog_history = []
        self.p0 = p0_feature_id

    def _stance(self, fid):
        if fid % 5 == 0:
            return "uncertain"
        if fid % 2 == 0:
            return "accept"
        return "reject"

    def respond_ask(self, asked_feature_ids):
        self.ask_log.append(list(asked_feature_ids))
        accepted, rejected, uncertain = [], [], []
        for f in asked_feature_ids:
            s = self._stance(f)
            (accepted if s == "accept" else rejected if s == "reject" else uncertain).append(f)
        self.last_ask = {"accepted": accepted, "rejected": rejected, "uncertain": uncertain}
        return {
            "utterance": "stub-ask",
            "accepted_ids": accepted,
            "rejected_ids": rejected,
            "uncertain_ids": uncertain,
        }

    def respond_rec(self, item_ids):
        accepted = [item_ids[0]] if item_ids else []
        rejected = [i for i in item_ids if i not in accepted]
        return {"utterance": "stub-rec", "accepted_ids": accepted, "rejected_ids": rejected}

    def respond_ask_large(self, large_feature_id, member_feature_ids):
        return {"accepted": True}


class ScriptedPolicy:
    """Picks (action, sorted_actions) directly from cand, bypassing the GNN agent.

    Asks (feature action) for the first `ask_turns` steps, then recommends (item
    action). Falls back to recommend when no candidate feature is available.
    """

    def __init__(self, ask_turns=6):
        self.ask_turns = ask_turns
        self.t = 0

    def act(self, cand):
        cand_feature, cand_item = list(cand[0]), list(cand[1])
        want_ask = self.t < self.ask_turns and len(cand_feature) > 0
        self.t += 1
        if want_ask:
            action = cand_feature[0]
            sorted_actions = cand_feature + cand_item
        else:
            action = cand_item[0]
            sorted_actions = cand_item + cand_feature
        return action, sorted_actions
