"""Tier 1: dependencies importable + OPENAI_API_KEY present.

torch/dgl FAIL here means the persona env (check 4) and the real eval cannot
run on this machine. openai/key FAIL only blocks the live call (check 5) and the
real evaluate_persona run; the offline checks still work.
"""

import importlib

from _common import setup, check, summarize


def _import(modname, attr="__version__"):
    def fn():
        m = importlib.import_module(modname)
        ver = getattr(m, attr, "?")
        print(f"        {modname} = {ver}")
    return fn


def _openai_key():
    from dotenv import load_dotenv
    import os
    load_dotenv()
    key = os.environ.get("OPENAI_API_KEY", "")
    assert key and key.strip(), "OPENAI_API_KEY missing/empty in environment/.env"
    print(f"        OPENAI_API_KEY set (len={len(key)})")


def run():
    setup()
    print("[check_1] dependencies & credentials")
    results = [
        ("import numpy", check("import numpy", _import("numpy"))),
        ("import torch", check("import torch", _import("torch"))),
        ("import dgl", check("import dgl", _import("dgl"))),
        ("import openai", check("import openai", _import("openai"))),
        ("import dotenv", check("import dotenv", _import("dotenv", "__name__"))),
        ("OPENAI_API_KEY", check("OPENAI_API_KEY", _openai_key)),
    ]
    return summarize(results, "check_1 imports")


if __name__ == "__main__":
    import sys
    sys.exit(run())
