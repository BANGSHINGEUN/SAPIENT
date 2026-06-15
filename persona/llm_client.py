"""Thin OpenAI JSON client used by the persona simulator.

Reads ``OPENAI_API_KEY`` from the environment / ``.env`` (same dotenv pattern as
``wandb_utils.py``). Returns parsed JSON dicts; retries on transient/parse
errors. Callers are responsible for validating the returned schema and falling
back to a safe default (treat as ``uncertain``) on hard failure.
"""

import hashlib
import json
import os
import time


class OpenAIJSONClient:
    def __init__(self, model="gpt-4o-mini", max_retries=3, request_timeout=30,
                 reasoning_effort=None, cache_decisions=False):
        try:
            from dotenv import load_dotenv
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Install openai and python-dotenv (`pip install openai python-dotenv`) "
                "before using the LLM persona simulator."
            ) from exc

        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment / .env file.")
        # per-request timeout so a stalled connection never hangs the whole eval
        self._client = OpenAI(api_key=api_key, timeout=request_timeout)
        self.model = model
        self.max_retries = max_retries
        # gpt-5 / o-series do hidden "reasoning" by default which dominates latency
        # for simple accept/reject classification; "minimal"/"low" cuts it massively.
        # Only sent for reasoning models (gpt-4o etc. would reject the param).
        self.reasoning_effort = reasoning_effort
        # Decision caching: return the same parsed answer for an identical prompt.
        # Makes the persona a DETERMINISTIC function of (persona, conversation,
        # action), so an MCTS user's rollouts on the same path get the same reward
        # -> reward differences reflect action quality, not LLM sampling noise
        # (and identical prompts across rollouts/epochs skip the API call entirely).
        self.cache_decisions = cache_decisions
        self._decision_cache = {}

    def _supports_reasoning(self):
        m = (self.model or "").lower()
        return m.startswith("gpt-5") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4")

    def complete_json(self, system_prompt, user_prompt):
        """Return a parsed JSON object, or None if all retries fail."""
        cache_key = None
        if self.cache_decisions:
            cache_key = hashlib.md5(
                (system_prompt + "\x00" + user_prompt).encode("utf-8")).hexdigest()
            if cache_key in self._decision_cache:
                return self._decision_cache[cache_key]

        last_err = None
        kwargs = {}
        if self.reasoning_effort and self._supports_reasoning():
            kwargs["reasoning_effort"] = self.reasoning_effort
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    **kwargs,
                )
                result = json.loads(resp.choices[0].message.content)
                if cache_key is not None:
                    self._decision_cache[cache_key] = result  # cache successes only
                return result
            except Exception as err:  # network / rate-limit / JSON parse
                last_err = err
                print(f"[persona] LLM call attempt {attempt + 1}/{self.max_retries} failed: {err}")
                time.sleep(min(2 ** attempt, 8))
        print(f"[persona] LLM call failed after {self.max_retries} retries: {last_err}")
        return None
