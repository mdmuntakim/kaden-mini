"""Unit and mocked integration tests for default auto-web search in hwad."""
from pathlib import Path
from unittest.mock import patch

from agent.web_search import SearchResult, WebSearchEngine
from chat_hwad_numpy import handle_prompt, load_gguf_100k


def test_backend_chain_routing():
    eng = WebSearchEngine(backend="auto")
    assert eng._backend_chain("latest Python version")[0] == "python_release"
    assert eng._backend_chain("What is the weather in London?")[0] == "weather"
    assert eng._backend_chain("define entropy")[0] == "dictionary"
    assert "wikidata" in eng._backend_chain("Who created Python?")
    assert "wikipedia" in eng._backend_chain("Who created Python?")


def test_auto_web_no_flag_required_and_local_identity_math():
    model, _, bpe = load_gguf_100k(Path("models/hwad-1m.gguf"))
    mock_docs = [
        SearchResult(
            title="Python (programming language)",
            url="https://en.wikipedia.org/wiki/Python_(programming_language)",
            snippet="Python was created by Guido van Rossum and first released in 1991.",
        ),
        SearchResult(
            title="Paris",
            url="https://en.wikipedia.org/wiki/Paris",
            snippet="Paris is the capital and largest city of France.",
        ),
        SearchResult(
            title="Python 3.13 (Current Stable Release)",
            url="https://www.python.org/downloads/",
            snippet="The latest stable Python release is Python 3.13.x.",
        ),
    ]
    eng = WebSearchEngine(backend="mock", mock_documents=mock_docs)

    # 1. Auto-web triggers for factual/encyclopedic questions (no --web flag)
    _, out_py = handle_prompt("Who created Python?", model=model, bpe=bpe, engine=eng)
    assert "[Web Research — external sources" in out_py
    assert "Guido van Rossum" in out_py
    assert "UTC" in out_py
    assert "https://en.wikipedia.org/wiki/Python_(programming_language)" in out_py

    _, out_fr = handle_prompt("What is the capital of France?", model=model, bpe=bpe, engine=eng)
    assert "Paris" in out_fr and "[1]" in out_fr

    # 2. Fictional entity -> honest unverifiable message (no made-up answer)
    empty_eng = WebSearchEngine(backend="mock", mock_documents=[])
    _, out_zorb = handle_prompt("What is Zorblax?", model=model, bpe=bpe, engine=empty_eng)
    assert "couldn't verify" in out_zorb.lower()

    # 3. Identity & math stay local without web
    dec_hi, out_hi = handle_prompt("Hello!", model=model, bpe=bpe, engine=eng)
    assert dec_hi.intent == "identity" and "[Model Weights]" in out_hi
    dec_m, out_m = handle_prompt("What is 15% of 240?", model=model, bpe=bpe, engine=eng)
    assert dec_m.intent == "math" and "36" in out_m

    # 4. Offline (--no-web / engine=None) never crashes
    _, out_off = handle_prompt("What is Minecraft?", model=model, bpe=bpe, engine=None)
    assert "[Model Weights]" in out_off


def test_offline_error_returns_honest_message():
    model, _, bpe = load_gguf_100k(Path("models/hwad-1m.gguf"))
    eng = WebSearchEngine(backend="auto", max_retries=0)
    with patch.object(eng, "search", side_effect=ConnectionError("DNS resolution failed")):
        _, out = handle_prompt("Who won the 2022 FIFA World Cup?", model=model, bpe=bpe, engine=eng)
    assert "couldn't verify this online right now" in out.lower()
    assert "DNS resolution failed" in out


def test_python_release_mock_parser():
    eng = WebSearchEngine(backend="python_release", max_retries=0)
    fake_json = '[{"cycle": "3.13", "latest": "3.13.2", "latestReleaseDate": "2025-02-04"}]'
    with patch.object(eng, "_http_get", return_value=(200, fake_json)):
        hits = eng._search_python_release("latest Python version", 3)
    assert len(hits) == 1
    assert "3.13.2" in hits[0].snippet and "1989" not in hits[0].snippet


if __name__ == "__main__":
    test_backend_chain_routing()
    test_auto_web_no_flag_required_and_local_identity_math()
    test_offline_error_returns_honest_message()
    test_python_release_mock_parser()
    print("All auto-web tests passed (auto trigger, mock providers, honest fallback, python_release freshness, local identity/math)!")
