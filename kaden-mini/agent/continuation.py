"""Similar-file, codebase, and app continuation engine.

Indexes a local project directory using pure-Python BM25 token scoring plus
import/path/extension affinity so the model can continue writing files or apps
consistent with the existing repository conventions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re


DEFAULT_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".c", ".cpp", ".h", ".hpp",
    ".rs", ".go", ".rb", ".php", ".cs", ".swift", ".md", ".yaml", ".yml", ".json",
    ".toml", ".html", ".css", ".sql", ".sh",
}

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    "dist", "build", "target", ".next", ".mypy_cache", "runs", "artifacts",
}

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
LANG_TAG_MAP = {
    ".c": "<|language_c|>",
    ".h": "<|language_c|>",
    ".cpp": "<|language_cpp|>",
    ".hpp": "<|language_cpp|>",
    ".java": "<|language_java|>",
    ".kt": "<|language_kotlin|>",
    ".py": "<|language_python|>",
}


@dataclass
class FileMatch:
    path: Path
    relative_path: str
    score: float
    preview: str
    content: str


class WorkspaceContinuator:
    """Finds similar files in a repo/app and builds FIM or multi-file continuation prompts."""

    def __init__(self, root: str | Path, extensions: set[str] | None = None, max_file_bytes: int = 200_000):
        self.root = Path(root).resolve()
        self.extensions = extensions or DEFAULT_EXTENSIONS
        self.max_file_bytes = max_file_bytes
        self._docs: list[tuple[Path, str, str, Counter[str], int]] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0
        self.index()

    def _tokenize(self, text: str) -> list[str]:
        return [t.lower() for t in TOKEN_RE.findall(text)]

    def index(self) -> int:
        self._docs.clear()
        self._df.clear()
        total_len = 0
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in self.extensions:
                continue
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not content.strip():
                continue
            rel = str(path.relative_to(self.root))
            tokens = self._tokenize(rel + "\n" + content)
            tf = Counter(tokens)
            for term in tf:
                self._df[term] += 1
            self._docs.append((path, rel, content, tf, len(tokens)))
            total_len += len(tokens)
        self._avg_len = (total_len / len(self._docs)) if self._docs else 1.0
        return len(self._docs)

    def _bm25(self, q_tokens: list[str], tf: Counter[str], doc_len: int, k1: float = 1.5, b: float = 0.75) -> float:
        n_docs = len(self._docs)
        if n_docs == 0:
            return 0.0
        score = 0.0
        for term in set(q_tokens):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / self._avg_len))
            score += idf * (freq * (k1 + 1.0)) / denom
        return score

    def find_similar(
        self,
        query_text: str,
        target_path: str | Path | None = None,
        top_k: int = 4,
    ) -> list[FileMatch]:
        """Rank indexed files by BM25 content similarity + same-extension / sibling-dir boost."""
        q_tokens = self._tokenize(query_text)
        target_resolved = Path(target_path).resolve() if target_path else None
        target_ext = target_resolved.suffix.lower() if target_resolved else ""
        target_parent = target_resolved.parent if target_resolved else None

        matches: list[FileMatch] = []
        for path, rel, content, tf, doc_len in self._docs:
            if target_resolved and path == target_resolved:
                continue
            score = self._bm25(q_tokens, tf, doc_len)
            if target_ext and path.suffix.lower() == target_ext:
                score *= 1.25
            if target_parent and path.parent == target_parent:
                score *= 1.20
            if score > 0.0:
                preview = "\n".join(content.splitlines()[:8])
                matches.append(FileMatch(path, rel, score, preview, content))

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:top_k]

    def build_continuation_prompt(
        self,
        prefix: str,
        suffix: str = "",
        target_path: str | Path | None = None,
        repo_name: str | None = None,
        top_k: int = 3,
        max_context_chars: int = 8000,
    ) -> str:
        """Assemble a repo-aware continuation or Fill-in-the-Middle (FIM) prompt."""
        query = f"{target_path or ''}\n{prefix[-1500:]}\n{suffix[:500]}"
        similar = self.find_similar(query, target_path=target_path, top_k=top_k)

        parts: list[str] = []
        repo = repo_name or self.root.name
        parts.append(f"<|repo|>{repo}")

        budget = max_context_chars
        for m in similar:
            if budget <= 0:
                break
            lang_tag = LANG_TAG_MAP.get(m.path.suffix.lower(), "")
            snippet = m.content[: min(len(m.content), budget)]
            parts.append(f"<|file|><|path|>{m.relative_path}\n{lang_tag}{snippet}")
            budget -= len(snippet)

        rel_target = str(target_path) if target_path else "continuation.txt"
        lang_tag = LANG_TAG_MAP.get(Path(rel_target).suffix.lower(), "")
        if suffix:
            parts.append(
                f"<|file|><|path|>{rel_target}\n{lang_tag}"
                f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"
            )
        else:
            parts.append(f"<|file|><|path|>{rel_target}\n{lang_tag}{prefix}")
        return "\n".join(parts)
