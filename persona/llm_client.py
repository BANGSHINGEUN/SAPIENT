"""Thin OpenAI JSON client used by the persona simulator.

Reads ``OPENAI_API_KEY`` from the environment / ``.env`` (same dotenv pattern as
``wandb_utils.py``). Returns parsed JSON dicts; retries on transient/parse
errors. Callers are responsible for validating the returned schema and falling
back to a safe default (treat as ``uncertain``) on hard failure.
"""

import json
import os
import time


class OpenAIJSONClient:
    def __init__(self, model="gpt-4o-mini", temperature=0.7, max_retries=3, request_timeout=30):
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
        self.temperature = temperature
        self.max_retries = max_retries

    def complete_json(self, system_prompt, user_prompt):
        """Return a parsed JSON object, or None if all retries fail."""
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return json.loads(resp.choices[0].message.content)
            except Exception as err:  # network / rate-limit / JSON parse
                last_err = err
                print(f"[persona] LLM call attempt {attempt + 1}/{self.max_retries} failed: {err}")
                time.sleep(min(2 ** attempt, 8))
        print(f"[persona] LLM call failed after {self.max_retries} retries: {last_err}")
        return None
