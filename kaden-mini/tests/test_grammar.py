"""Automated regression test for hwad-1m grammar suite & canonical 10/10 identity."""
from pathlib import Path

from benchmarks.grammar_eval import build_grammar_suite, check_output_grammar
from chat_hwad_numpy import generate_text, load_gguf_100k


def test_grammar_rubric_catches_gibberish():
    assert check_output_grammar("I am hwad, a small English AI model.")[0] is True
    assert check_output_grammar("")[0] is False
    assert check_output_grammar("and and and and")[0] is False
    assert check_output_grammar("rererere")[0] is False
    assert check_output_grammar("I nus meldef sere sk an a sone rakt.")[0] is False


def test_grammar_suite_size_and_categories():
    suite = build_grammar_suite()
    assert len(suite) == 520
    cats = {x["category"] for x in suite}
    assert "novel_entity" in cats and "nonsense_ood" in cats and "coding" in cats


def test_hwad_1m_canonical_10_of_10_clean():
    model, meta, bpe = load_gguf_100k(Path("models/hwad-1m.gguf"))
    assert meta["general.name"] == "hwad"
    prompts = [x["prompt"] for x in build_grammar_suite()[:10]]
    for p in prompts:
        out = generate_text(model, f"User: {p}\nAI: ", bpe=bpe, max_new_tokens=64, temperature=0.0)
        ok, reasons = check_output_grammar(out)
        assert ok, f"Canonical prompt failed: {p!r} -> {out!r} ({reasons})"
        assert "hwad1" not in out.lower(), f"Legacy hwad1 leak: {out!r}"


if __name__ == "__main__":
    test_grammar_rubric_catches_gibberish()
    test_grammar_suite_size_and_categories()
    test_hwad_1m_canonical_10_of_10_clean()
    print("All grammar tests passed (rubric catches gibberish, 520-prompt suite intact, hwad-1m 10/10 canonical clean)!")
