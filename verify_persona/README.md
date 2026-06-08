# Persona simulator verification harness

Tiered checks to confirm the LLM persona simulator (`persona/`,
`RL/env_llm_persona.py`, `evaluate_persona.py`) is wired up correctly on a new
machine — **before** spending a checkpoint or LLM dollars on a full run.

Run from anywhere; each script `chdir`s to the repo root itself.

```bash
python verify_persona/run_all.py                                  # offline, checks 1-4
python verify_persona/run_all.py --live --llm_model gpt-4o-mini   # + 1 live OpenAI call
```

Exits nonzero if any tier FAILs.

## Tiers

| # | Script | Needs | What it proves |
|---|--------|-------|----------------|
| 1 | `check_1_imports.py` | — | `numpy/torch/dgl/openai/dotenv` import; `OPENAI_API_KEY` set in `.env` |
| 2 | `check_2_data_renderer.py` | data files | Yelp tag/item files load; `kg` feature ids (590) == renderer label map; feature/item cards render & round-trip |
| 3 | `check_3_persona_simulator.py` | data files | persona built from history with **no target leakage**; `respond_ask/rec/ask_large` map scores→accept/reject/uncertain & utility threshold |
| 4 | `check_4_env_rollout.py` | **torch+dgl** + `tmp/yelp_star/embeds/transe.pkl` | drives `LLMPersonaRecommendEnv` through full episodes with a stub simulator: episodes finish, `p0` never goes through the LLM, `uncertain` features stay out of the policy state & action space, accepted features prune candidates, divergence metrics populate |
| 5 | `check_5_llm_live.py` | torch-free; **OpenAI key + network** | one real `respond_ask` + `respond_rec`; prints utterances so you can eyeball realism (opt-in via `--live`) |

Checks 2 and 3 need no GPU/network and run anywhere. Check 4 needs the same
environment as training (torch+dgl, the embeds). Check 5 makes ~2 paid calls.

## Expected results

- **This sandbox** (no torch/dgl/openai, empty key): checks **2 & 3 PASS**;
  checks **1 & 4 FAIL** on the missing imports — that's expected and just
  confirms the offline scripts themselves are correct.
- **Server** (deps + key + embeds): checks **1–4 PASS**; add `--live` for 5.

## After the harness passes

Run the real end-to-end smoke on a small slice (needs a trained checkpoint):

```bash
python evaluate_persona.py --data_name YELP_STAR --load_rl_epoch <ckpt> \
    --llm_model gpt-4o-mini --persona_eval_size 30
```

Then inspect the printed personas/utterances for the first few tuples and check
that `persona/feature_disagreement_rate` lands in a sane band (~10–30%).
```
