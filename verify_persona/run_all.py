"""Run the persona verification suite.

  python verify_persona/run_all.py                       # offline checks 1-4
  python verify_persona/run_all.py --live --llm_model gpt-4o-mini  # + live call

Exits nonzero if any check FAILs. Each tier is isolated: an ImportError in the
heavy env check (torch/dgl missing) is reported as a FAIL for that tier only,
the others still run.
"""

import argparse
import importlib
import sys

from _common import setup, summarize


def _run_module(modname, **kwargs):
    """Import a check module and call its run(); return its exit code (0/1)."""
    try:
        mod = importlib.import_module(modname)
        return mod.run(**kwargs)
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] {modname} crashed at import/run: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1


def main():
    setup()
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", help="include the live OpenAI call (check 5)")
    p.add_argument("--llm_model", default="gpt-4o-mini")
    args = p.parse_args()

    tiers = [
        ("check_1 imports", "check_1_imports", {}),
        ("check_2 data/renderer", "check_2_data_renderer", {}),
        ("check_3 persona/simulator", "check_3_persona_simulator", {}),
        ("check_4 env rollout", "check_4_env_rollout", {}),
        ("check_6 dead-end + last-turn", "check_6_deadend_lastturn", {}),
    ]
    if args.live:
        tiers.append(("check_5 live LLM", "check_5_llm_live",
                      {"live": True, "model": args.llm_model}))

    overall = []
    for title, modname, kwargs in tiers:
        print("\n" + "#" * 60)
        code = _run_module(modname, **kwargs)
        overall.append((title, "PASS" if code == 0 else "FAIL"))

    exit_code = summarize(overall, "OVERALL")
    if not args.live:
        print("  (check_5 live LLM skipped; re-run with --live to include it)")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
