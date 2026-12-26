"""Unit tests for web search and workspace continuation (zero PyTorch required)."""
from pathlib import Path
import tempfile
from agent.web_search import SearchResult, WebSearchEngine
from agent.continuation import WorkspaceContinuator


def test_web_search_mock_and_context():
    docs = [
        SearchResult(
            title="Python asyncio docs",
            url="https://docs.python.org/3/library/asyncio.html",
            snippet="asyncio is a library to write concurrent code using async/await syntax.",
        ),
        SearchResult(
            title="Rust ownership guide",
            url="https://doc.rust-lang.org/book/",
            snippet="Ownership is Rust's most unique feature enabling memory safety.",
        ),
    ]
    engine = WebSearchEngine(backend="mock", mock_documents=docs)
    results = engine.search("python asyncio async", max_results=2)
    assert len(results) >= 1
    assert "asyncio" in results[0].title.lower()
    ctx = engine.format_tool_context("python asyncio", results)
    assert "<|tool|>" in ctx and "https://docs.python.org/3/library/asyncio.html" in ctx


def test_html_to_text():
    html = "<html><head><style>.a{}</style></head><body><h1>Hello</h1><script>evil()</script><p>World &amp; code</p></body></html>"
    text = WebSearchEngine.html_to_text(html)
    assert "Hello" in text and "World & code" in text
    assert "evil()" not in text


def test_workspace_continuator_and_fim():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "auth.py").write_text("def verify_token(token: str) -> bool:\n    return token.startswith('tok_')\n")
        (root / "billing.py").write_text("def compute_invoice_total(items):\n    return sum(i.price for i in items)\n")
        (root / "session.py").write_text("def load_session(token: str):\n    pass\n")

        cont = WorkspaceContinuator(root)
        matches = cont.find_similar("verify_token session token", target_path=root / "session.py", top_k=2)
        assert len(matches) >= 1
        assert matches[0].relative_path == "auth.py"

        fim_prompt = cont.build_continuation_prompt(
            prefix="def load_session(token: str):\n    if ",
            suffix="\n    return {'ok': True}\n",
            target_path=root / "session.py",
        )
        assert "<|fim_prefix|>" in fim_prompt
        assert "<|fim_suffix|>" in fim_prompt
        assert "<|fim_middle|>" in fim_prompt
        assert "auth.py" in fim_prompt


if __name__ == "__main__":
    test_web_search_mock_and_context()
    test_html_to_text()
    test_workspace_continuator_and_fim()
    print("All agent unit tests passed!")
