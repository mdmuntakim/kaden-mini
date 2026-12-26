"""Unified verification suite for `hwad` (100K, 350K, 1M GGUF + hwad-4b config + tools + RAG + agent)."""
import json
from pathlib import Path
import py_compile
import tempfile
import yaml

from agent.tools import route_intent, solve_math, solve_unit_or_date
from agent.web_search import WIKIPEDIA_USER_AGENT, WebSearchEngine, normalize_search_query
from chat_hwad_numpy import generate_text, load_gguf_100k
from hwad_agent import HwadDevAgent
from scripts.data_pipeline import clean_and_decontaminate
from scripts.scaling_estimator import build_tier_estimate


CANONICAL_HWAD = [
    ("Hello!", "hwad"),
    ("Who are you?", "hwad"),
    ("What is your name?", "hwad"),
    ("What can you do?", "english"),
    ("Can you search the internet?", "web_search"),
    ("What is a Transformer?", "self-attention"),
    ("What is a KV-cache?", "faster"),
    ("What is GGUF?", "binary"),
    ("What is Python?", "programming"),
    ("Goodbye!", "hwad"),
]


def test_all_three_unified_hwad_models():
    for mp in ["models/hwad-100k.gguf", "models/hwad-350k.gguf", "models/hwad-1m.gguf"]:
        m, meta, bpe = load_gguf_100k(mp)
        assert meta["general.name"] == "hwad"
        for q, needle in CANONICAL_HWAD:
            reply = generate_text(m, f"User: {q}\nAI: ", bpe=bpe, max_new_tokens=60, temperature=0.0)
            assert needle in reply.lower(), f"{mp}: expected {needle!r} in reply to {q!r}, got {reply!r}"
            assert "hwad1" not in reply.lower(), f"{mp}: stale hwad1 branding in {reply!r}"


def test_hwad_4b_config_and_pytorch_script():
    cfg = yaml.safe_load(Path("configs/tiers/05b_4b.yaml").read_text(encoding="utf-8"))
    est = build_tier_estimate(cfg)
    assert est["tier"] == "hwad-4b"
    assert 3_800_000_000 <= est["total_params"] <= 4_200_000_000
    py_compile.compile("scripts/train_pytorch_tier.py", doraise=True)


def test_tools_sympy_and_web_rag():
    assert "= 36" in (solve_math("15% of 240") or "")
    assert "3*x**2" in (solve_math("derivative of x^3") or "")
    assert "37.7778 C" in (solve_unit_or_date("100 F to C") or "")
    assert "hwad/1.0" in WIKIPEDIA_USER_AGENT
    assert normalize_search_query("Who created Python?") == "python programming language"
    assert normalize_search_query("What is the capital of France?") == "france"

    eng = WebSearchEngine(backend="auto", max_retries=0)
    eng._http_get = lambda url, headers=None, user_agent=None: (
        200,
        json.dumps([
            "Python",
            ["Python (programming language)"],
            ["Created by Guido van Rossum."],
            ["https://en.wikipedia.org/wiki/Python_(programming_language)"],
        ]),
    ) if "opensearch" in url else (429, "automated")
    hits = eng.search("Who created Python?", max_results=1)
    assert len(hits) == 1 and "Guido van Rossum" in hits[0].snippet


def test_data_decontamination_and_agent_repair_loop():
    kept, stats = clean_and_decontaminate(
        ["Safe unique text about distributed training.", "Contact a@b.com api_key=sk-1234567890abcdef", "eval leak prompt here now"],
        eval_texts=["eval leak prompt here now"],
        min_chars=10,
        decontam_n=5,
    )
    assert len(kept) == 1 and stats.dropped_pii == 1 and stats.dropped_contaminated == 1

    with tempfile.TemporaryDirectory() as tmp:
        ag = HwadDevAgent(workspace=tmp, auto_confirm=True)
        ag.write_file("calc.py", "def add(a, b):\n    return a - b\n")
        ag.write_file("test_calc.py", "import unittest\nfrom calc import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\nif __name__ == '__main__':\n    unittest.main()\n")
        res = ag.run_test_fix_loop("calc.py", "python3 -m unittest test_calc.py", lambda c, e: c.replace("a - b", "a + b"))
        assert res["status"] == "passed" and res["attempts"] == 2


if __name__ == "__main__":
    test_all_three_unified_hwad_models()
    test_hwad_4b_config_and_pytorch_script()
    test_tools_sympy_and_web_rag()
    test_data_decontamination_and_agent_repair_loop()
    print("All unified hwad tests passed (3/3 models 10/10 hwad identity, 4B config, SymPy, Web RAG, decontamination, repair loop)!")
