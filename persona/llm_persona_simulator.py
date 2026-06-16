"""LLM persona user simulator.

Judges accept / reject / uncertain for asked features and recommended items from
a private persona + conversation history + rendered option cards. It never sees
the hidden target item, so its decisions can legitimately diverge from SAPIENT's
oracle: it can reject a feature the target happens to have, or accept a
non-target item that fits the persona.
"""

import json

from .persona_builder import build_persona_card


def _coerce_int(x):
    """Best-effort int() for an LLM-supplied id. Returns None on junk (e.g. a
    malformed JSON fragment) so one bad feedback entry can't crash the episode."""
    try:
        return int(x)
    except (TypeError, ValueError):
        return None

_SEPARATING = (
    "You are not an oracle for any hidden target item. Answer only from the "
    "private persona and the conversation so far. Do not accept a feature only "
    "because it could be a tag somewhere; an item does not need to be any "
    "specific target."
)

ASK_SYSTEM = (
    "You are simulating a Yelp user in a restaurant/place recommendation "
    "conversation. " + _SEPARATING + "\n"
    "For each offered feature: accept (score 1..2) if it clearly fits the current "
    "intent; reject (score -1..-2) if it conflicts; mark uncertain (score 0) if "
    "it is neutral, too broad, or you don't care. Consider context and "
    "trade-offs. Return JSON only."
)

REC_SYSTEM = (
    "You are simulating a Yelp user deciding whether to accept a recommendation. "
    + _SEPARATING + "\n"
    "Evaluate each item as a real person would: accept only if you would "
    "realistically choose it now (rate utility 0..10), reject if it violates "
    "important constraints. If none is good enough, reject all. Return JSON only."
)

LARGE_SYSTEM = (
    "You are simulating a Yelp user. " + _SEPARATING + "\n"
    "The recommender asks about a broad category of features. Say whether you are "
    "interested in this broad direction for your current outing. Return JSON only."
)

SUMMARY_SYSTEM = (
    "You are simulating a Yelp user who has ALREADY decided which options to accept "
    "or reject. " + _SEPARATING + "\n"
    "Write ONE short first-person sentence giving your overall reaction to the whole "
    "set. It must be consistent with the decision given and speak about the set as a "
    "whole, not just one option. Return JSON only."
)


class LLMPersonaSimulator:
    def __init__(self, renderer, client, rec_accept_utility=7, persona_top_k=8,
                 cache_persona=True, verbose=True, cache_decisions=False):
        self.renderer = renderer
        self.client = client
        self.rec_accept_utility = rec_accept_utility
        self.feature_accept_min = 1
        self.persona_top_k = persona_top_k
        # cache built personas by (user_id, p0) to avoid re-calling the LLM on
        # every reset (same user is reset num_rollouts times during training).
        self.cache_persona = cache_persona
        self._persona_cache = {}
        # context-free per-(user_id, feature/item id) decision cache. Makes the
        # persona a DETERMINISTIC function of (persona, id) independent of the
        # conversation history -> an MCTS user's rollouts on the same path get the
        # same reward (clean tree/ranking signal) and duplicate (user,id) judgements
        # skip the API call. Only the uncached ids are sent, in one batched call.
        self.cache_decisions = cache_decisions
        self._ask_cache = {}
        self._rec_cache = {}
        # verbose=False (training) skips the cosmetic 2nd "utterance" LLM call
        # and per-turn prints; the accept/reject decisions are unaffected.
        self.verbose = verbose
        self.persona = None
        self.dialog_history = []

    # -- episode lifecycle --------------------------------------------
    def ensure_persona(self, kg, user_id, p0_feature_id):
        """Build the persona for a new episode (called from env.reset)."""
        key = (int(user_id), int(p0_feature_id))
        if self.cache_persona and key in self._persona_cache:
            self.persona = self._persona_cache[key]
        else:
            self.persona = build_persona_card(
                kg, user_id, p0_feature_id, self.renderer,
                client=self.client, top_k=self.persona_top_k,
            )
            if self.cache_persona:
                self._persona_cache[key] = self.persona
        # strictness (history-derived, in [0.3, 0.9]) drives how picky accepts are:
        # a stricter persona needs higher utility to accept a recommendation and
        # only accepts strongly-liked features.
        s = float(self.persona.get("strictness", 0.6))
        self.rec_accept_utility = round(min(9.5, max(5.0, 5.5 + 3.0 * s)), 1)
        self.feature_accept_min = 2 if s >= 0.7 else 1
        self.dialog_history = []

    def _history_text(self):
        if not self.dialog_history:
            return "(no turns yet)"
        return "\n".join(
            f"- recommender {h['action']}; you said: {h['utterance']}"
            for h in self.dialog_history
        )

    def _persona_text(self):
        return json.dumps(self.persona, ensure_ascii=False, indent=2)

    def _strictness_text(self):
        s = float(self.persona.get("strictness", 0.6)) if isinstance(self.persona, dict) else 0.6
        return (
            f"Your strictness is {s:.2f} on a 0..1 scale (0 = very easy-going, "
            f"1 = very hard to please). The higher it is, the more demanding you "
            f"are: rate utility lower and accept only options that clearly fit."
        )

    def _overall_utterance(self, decision_summary, fallback):
        """One holistic sentence grounded on the already-resolved decision.

        Runs a second LLM call that receives the *resolved* accept/reject outcome,
        so the spoken summary covers the whole set yet cannot contradict it. Falls
        back to `fallback` (a deterministic single-reason line) on any failure.
        """
        prompt = (
            f"Private persona:\n{self._persona_text()}\n\n"
            f"Your decision (already made):\n{decision_summary}\n\n"
            "In one short first-person sentence, give your overall reaction to the "
            "whole set, consistent with the decision above (do not contradict it). "
            "Return JSON: {\"utterance\": string}"
        )
        out = self.client.complete_json(SUMMARY_SYSTEM, prompt)
        if isinstance(out, dict):
            u = out.get("utterance")
            if isinstance(u, str) and u.strip():
                return u.strip()
        return fallback

    def _decide(self, ids, cache, system_prompt, build_prompt, feedback_key):
        """Return ``{int(id): feedback_dict}`` for the given feature/item ids.

        cache_decisions=False: one LLM call with the full conversation context
        (original behaviour). cache_decisions=True: per-(user_id, id) cache that is
        independent of conversation history; only the uncached ids are sent, in a
        single batched call, and each id's answer is memoised (None if the model
        omitted it -> treated as uncertain) so it is never re-queried.
        """
        def parse(out):
            d = {}
            if isinstance(out, dict):
                for fb in out.get(feedback_key, []) or []:
                    if isinstance(fb, dict) and "id" in fb:
                        i = _coerce_int(fb["id"])
                        if i is not None:
                            d[i] = fb
            return d

        if not self.cache_decisions:
            return parse(self.client.complete_json(system_prompt, build_prompt(ids, True)))

        uid = int(self.persona.get("user_id", -1)) if isinstance(self.persona, dict) else -1
        missing = [i for i in ids if (uid, int(i)) not in cache]
        if missing:
            got = parse(self.client.complete_json(system_prompt, build_prompt(missing, False)))
            for i in missing:
                cache[(uid, int(i))] = got.get(int(i))  # None -> uncertain, not re-queried
        return {int(i): cache[(uid, int(i))] for i in ids if cache.get((uid, int(i))) is not None}

    # -- feature questions --------------------------------------------
    def respond_ask(self, asked_feature_ids):
        cards = [self.renderer.feature_card(f) for f in asked_feature_ids]

        def build_prompt(fids, with_history):
            c = [self.renderer.feature_card(f) for f in fids]
            hist = f"Conversation so far:\n{self._history_text()}\n\n" if with_history else ""
            return (
                f"Private persona:\n{self._persona_text()}\n\n"
                f"{self._strictness_text()}\n\n"
                f"{hist}"
                f"The recommender asks whether you like any of these features:\n"
                f"{json.dumps(c, ensure_ascii=False)}\n\n"
                "Return JSON: {\"feature_feedback\": "
                "[{\"id\": int, \"stance\": \"accept\"|\"reject\"|\"uncertain\", "
                "\"score\": -2|-1|0|1|2, \"reason\": string}]}. Each reason must be one "
                "sentence justifying that feature's own stance."
            )

        by_id = self._decide(asked_feature_ids, self._ask_cache, ASK_SYSTEM,
                             build_prompt, "feature_feedback")
        accepted, rejected, uncertain = [], [], []
        for fid in asked_feature_ids:
            fb = by_id.get(int(fid))
            score = fb.get("score") if isinstance(fb, dict) else None
            stance = fb.get("stance") if isinstance(fb, dict) else None
            if isinstance(score, (int, float)):
                # numeric score governs; threshold (feature_accept_min) scales with
                # strictness so a picky persona rejects mildly-liked features.
                if score >= self.feature_accept_min:
                    accepted.append(fid)
                elif score <= -1:
                    rejected.append(fid)
                else:
                    uncertain.append(fid)  # below accept threshold but not a reject
            elif stance == "accept":
                accepted.append(fid)
            elif stance == "reject":
                rejected.append(fid)
            else:
                uncertain.append(fid)  # missing / parse failure -> uncertain
        # Deterministic single-reason line, kept as a safe fallback.
        if accepted:
            fallback = (by_id.get(accepted[0], {}).get("reason")
                        or "These fit what I'm looking for.")
        elif rejected:
            fallback = (by_id.get(rejected[0], {}).get("reason")
                        or "None of these fit what I want.")
        else:
            fallback = "I don't feel strongly about these."
        # Holistic overall reaction grounded on the resolved decision (2nd call).
        lbl = {c["id"]: c["label"] for c in cards}
        notes = "; ".join(
            "{}: {}".format(lbl.get(i, i), by_id[i].get("reason", ""))
            for i in asked_feature_ids if i in by_id)
        decision_summary = (
            "Accepted features: {}. Rejected: {}. Neutral/uncertain: {}.\n"
            "Per-feature notes: {}".format(
                [lbl.get(i, i) for i in accepted] or "none",
                [lbl.get(i, i) for i in rejected] or "none",
                [lbl.get(i, i) for i in uncertain] or "none",
                notes,
            )
        )
        if self.verbose:
            utterance = self._overall_utterance(decision_summary, fallback)  # 2nd LLM call
        else:
            utterance = fallback  # deterministic; no extra LLM call during training
        self.dialog_history.append({"action": "asked features", "utterance": utterance})
        if self.verbose:
            # kept as print so the eval pipeline's stdout tee captures the dialog
            print('  [ask] offered : {}'.format([c["label"] for c in cards]))
            print('  [ask] persona : "{}"'.format(utterance))
            print('  [ask] -> acc={} rej={} unc={}'.format(
                [self.renderer.label(i) for i in accepted],
                [self.renderer.label(i) for i in rejected],
                [self.renderer.label(i) for i in uncertain]))
        return {
            "utterance": utterance,
            "accepted_ids": accepted,
            "rejected_ids": rejected,
            "uncertain_ids": uncertain,
        }

    # -- recommendations ----------------------------------------------
    def respond_rec(self, item_ids):
        cards = [self.renderer.item_card(i) for i in item_ids]

        def build_prompt(iids, with_history):
            c = [self.renderer.item_card(i) for i in iids]
            hist = f"Conversation so far:\n{self._history_text()}\n\n" if with_history else ""
            return (
                f"Private persona:\n{self._persona_text()}\n\n"
                f"{self._strictness_text()}\n\n"
                f"{hist}"
                f"The recommender recommends these items:\n"
                f"{json.dumps(c, ensure_ascii=False)}\n\n"
                "Return JSON: {\"item_feedback\": "
                "[{\"id\": int, \"decision\": \"accept\"|\"reject\", \"utility\": int, "
                "\"reason\": string}]}. Each reason must be one sentence justifying that "
                "item's own decision."
            )

        by_id = self._decide(item_ids, self._rec_cache, REC_SYSTEM, build_prompt, "item_feedback")
        # accept = decision==accept AND utility >= threshold; keep top-utility one
        candidates = []
        for iid in item_ids:
            fb = by_id.get(int(iid))
            if not isinstance(fb, dict):
                continue
            util = fb.get("utility", 0)
            if fb.get("decision") == "accept" and isinstance(util, (int, float)) \
                    and util >= self.rec_accept_utility:
                candidates.append((iid, util))
        accepted = []
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            accepted = [candidates[0][0]]
        rejected = [i for i in item_ids if i not in accepted]
        # Deterministic single-reason line, kept as a safe fallback.
        if accepted:
            fallback = (by_id.get(accepted[0], {}).get("reason")
                        or "This one fits what I'm looking for.")
        else:
            top = max(by_id.values(), key=lambda fb: fb.get("utility", 0), default=None)
            fallback = ((top or {}).get("reason")
                        or "None of these fit what I'm looking for right now.")
        # Holistic overall reaction, grounded on the resolved decision (2nd call).
        if accepted:
            attrs = self.renderer.item_card(accepted[0])["attributes"][:3]
            acc_desc = "#{} ({})".format(accepted[0], ", ".join(attrs))
        else:
            acc_desc = "none"
        notes = "; ".join(
            "#{}: {}".format(i, by_id[i].get("reason", "")) for i in item_ids if i in by_id)
        decision_summary = (
            "You accepted {} and rejected the rest of the {} recommended places.\n"
            "Per-item notes: {}".format(acc_desc, len(item_ids), notes)
        )
        if self.verbose:
            utterance = self._overall_utterance(decision_summary, fallback)  # 2nd LLM call
        else:
            utterance = fallback  # deterministic; no extra LLM call during training
        self.dialog_history.append({"action": "recommended items", "utterance": utterance})
        if self.verbose:
            print('  [rec] offered :')
            for c in cards:
                print('      {}'.format(
                    {"id": c["id"], "attrs": c["attributes"], "stars": c["stars"], "price": c["price"]}))
            print('  [rec] persona : "{}"'.format(utterance))
            print('  [rec] -> accepted: {}'.format(accepted))
        return {"utterance": utterance, "accepted_ids": accepted, "rejected_ids": rejected}

    # -- broad/large feature gate -------------------------------------
    def respond_ask_large(self, large_feature_id, member_feature_ids):
        category = self.renderer.large_label(large_feature_id)
        members = [self.renderer.label(f) for f in member_feature_ids]
        user_prompt = (
            f"Private persona:\n{self._persona_text()}\n\n"
            f"Conversation so far:\n{self._history_text()}\n\n"
            f"The recommender asks whether you care about this broad category: "
            f"\"{category}\" (examples of what it covers): "
            f"{json.dumps(members, ensure_ascii=False)}\n\n"
            "Return JSON: {\"stance\": \"accept\"|\"reject\", \"reason\": string}"
        )
        out = self.client.complete_json(LARGE_SYSTEM, user_prompt)
        accepted = isinstance(out, dict) and out.get("stance") == "accept"
        # stance and reason are one atomic decision, so the reason always justifies
        # the stance — surface it as the persona's spoken answer.
        reason = out.get("reason") if isinstance(out, dict) else None
        if isinstance(reason, str) and reason.strip():
            utterance = reason.strip()
        else:
            utterance = ("Yes, that direction works for me." if accepted
                         else "No, that's not what I'm after.")
        self.dialog_history.append({
            "action": f'asked whether you care about "{category}"',
            "utterance": utterance,
        })
        if self.verbose:
            print('  [ask_large] {} -> {}'.format(
                category, 'accept' if accepted else 'reject'))
            print('  [ask_large] persona : "{}"'.format(utterance))
        return {"accepted": accepted}
