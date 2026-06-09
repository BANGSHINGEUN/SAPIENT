"""LLM persona user simulator.

Judges accept / reject / uncertain for asked features and recommended items from
a private persona + conversation history + rendered option cards. It never sees
the hidden target item, so its decisions can legitimately diverge from SAPIENT's
oracle: it can reject a feature the target happens to have, or accept a
non-target item that fits the persona.
"""

import json

from .persona_builder import build_persona_card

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


class LLMPersonaSimulator:
    def __init__(self, renderer, client, rec_accept_utility=7, persona_top_k=8):
        self.renderer = renderer
        self.client = client
        self.rec_accept_utility = rec_accept_utility
        self.persona_top_k = persona_top_k
        self.persona = None
        self.dialog_history = []

    # -- episode lifecycle --------------------------------------------
    def ensure_persona(self, kg, user_id, p0_feature_id):
        """Build the persona for a new episode (called from env.reset)."""
        self.persona = build_persona_card(
            kg, user_id, p0_feature_id, self.renderer,
            client=self.client, top_k=self.persona_top_k,
        )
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

    # -- feature questions --------------------------------------------
    def respond_ask(self, asked_feature_ids):
        cards = [self.renderer.feature_card(f) for f in asked_feature_ids]
        user_prompt = (
            f"Private persona:\n{self._persona_text()}\n\n"
            f"Conversation so far:\n{self._history_text()}\n\n"
            f"The recommender asks whether you like any of these features:\n"
            f"{json.dumps(cards, ensure_ascii=False)}\n\n"
            "Return JSON: {\"utterance\": string, \"feature_feedback\": "
            "[{\"id\": int, \"stance\": \"accept\"|\"reject\"|\"uncertain\", "
            "\"score\": -2|-1|0|1|2, \"reason\": string}]}"
        )
        out = self.client.complete_json(ASK_SYSTEM, user_prompt)
        accepted, rejected, uncertain, by_id = [], [], [], {}
        if isinstance(out, dict):
            for fb in out.get("feature_feedback", []) or []:
                if isinstance(fb, dict) and "id" in fb:
                    by_id[int(fb["id"])] = fb
        for fid in asked_feature_ids:
            fb = by_id.get(int(fid))
            score = fb.get("score") if isinstance(fb, dict) else None
            stance = fb.get("stance") if isinstance(fb, dict) else None
            if isinstance(score, (int, float)) and score >= 1:
                accepted.append(fid)
            elif isinstance(score, (int, float)) and score <= -1:
                rejected.append(fid)
            elif stance == "accept":
                accepted.append(fid)
            elif stance == "reject":
                rejected.append(fid)
            else:
                uncertain.append(fid)  # missing / 0 / parse failure -> uncertain
        utterance = out.get("utterance", "") if isinstance(out, dict) else ""
        self.dialog_history.append({"action": "asked features", "utterance": utterance})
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
        user_prompt = (
            f"Private persona:\n{self._persona_text()}\n\n"
            f"Conversation so far:\n{self._history_text()}\n\n"
            f"The recommender recommends these items:\n"
            f"{json.dumps(cards, ensure_ascii=False)}\n\n"
            "Return JSON: {\"utterance\": string, \"item_feedback\": "
            "[{\"id\": int, \"decision\": \"accept\"|\"reject\", \"utility\": int, "
            "\"reason\": string}]}"
        )
        out = self.client.complete_json(REC_SYSTEM, user_prompt)
        by_id = {}
        if isinstance(out, dict):
            for fb in out.get("item_feedback", []) or []:
                if isinstance(fb, dict) and "id" in fb:
                    by_id[int(fb["id"])] = fb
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
        utterance = out.get("utterance", "") if isinstance(out, dict) else ""
        self.dialog_history.append({"action": "recommended items", "utterance": utterance})
        print('  [rec] offered : {}'.format(
            [{"id": c["id"], "attrs": c["attributes"], "stars": c["stars"], "price": c["price"]}
             for c in cards]))
        print('  [rec] persona : "{}"'.format(utterance))
        print('  [rec] -> accepted: {}'.format(accepted))
        return {"utterance": utterance, "accepted_ids": accepted, "rejected_ids": rejected}

    # -- broad/large feature gate -------------------------------------
    def respond_ask_large(self, large_feature_id, member_feature_ids):
        members = [self.renderer.label(f) for f in member_feature_ids]
        user_prompt = (
            f"Private persona:\n{self._persona_text()}\n\n"
            f"Conversation so far:\n{self._history_text()}\n\n"
            f"The recommender asks about this broad category (examples of what it "
            f"covers): {json.dumps(members, ensure_ascii=False)}\n\n"
            "Return JSON: {\"stance\": \"accept\"|\"reject\", \"reason\": string}"
        )
        out = self.client.complete_json(LARGE_SYSTEM, user_prompt)
        accepted = isinstance(out, dict) and out.get("stance") == "accept"
        print('  [ask_large] {} -> {}'.format(members, 'accept' if accepted else 'reject'))
        return {"accepted": accepted}
