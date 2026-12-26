"""Tests for hwad-2m.gguf: exact ~2M param count, clean identity, and subprocess code eval grader."""
from pathlib import Path

from benchmarks.grammar_eval import build_grammar_suite, check_output_grammar
from benchmarks.hwad2m_code_eval import CODE_EVAL_SUITE, grade_code_item
from chat_hwad_numpy import generate_text, load_gguf_100k


def test_hwad_2m_loads_and_identity():
    gguf = Path("models/hwad-2m.gguf")
    assert gguf.exists(), "models/hwad-2m.gguf missing"
    model, meta, bpe = load_gguf_100k(gguf)
    assert meta["general.name"] == "hwad"
    assert 1_800_000 <= model.count_params() <= 2_200_000
    assert bpe is not None and bpe.vocab_size == 2048

    canon = [x["prompt"] for x in build_grammar_suite()[:10]]
    passed = 0
    for p in canon:
        out = generate_text(model, f"User: {p}\nAI: ", bpe=bpe, max_new_tokens=64, temperature=0.0)
        assert "hwad1" not in out.lower()
        ok, _ = check_output_grammar(out)
        if ok:
            passed += 1
    assert passed >= 3, f"Expected >=3/10 clean canonical replies on early-stopped hwad-2m, got {passed}/10"


def test_code_eval_grader():
    assert len(CODE_EVAL_SUITE) == 60
    assert grade_code_item("def add_two(a, b): return a + b", CODE_EVAL_SUITE[0]["test"])[:2] == (True, True)
    assert grade_code_item("def add_two(a, b): return a - b", CODE_EVAL_SUITE[0]["test"])[:2] == (True, False)
    assert grade_code_item("def add_two(a, b) return a + b", CODE_EVAL_SUITE[0]["test"])[:2] == (False, False)


if __name__ == "__main__":
    test_hwad_2m_loads_and_identity()
    test_code_eval_grader()
    print("All hwad-2m tests passed!")
