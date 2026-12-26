"""Repository-aware, guarded task mode for multi-file coding work.

The language model proposes a plan and file contents; this module enforces
workspace boundaries, writes files atomically, compiles Python sources, and
optionally runs the repository's pytest suite. It does not execute arbitrary
shell commands emitted by the model.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


_FILE_BLOCK = re.compile(
    r'<file\s+path=["\']([^"\']+)["\']\s*>(.*?)</file\s*>',
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class FileResult:
    path: str
    status: str
    detail: str = ""


class TaskModeError(RuntimeError):
    """Raised when a task cannot safely be applied to the workspace."""


class TaskModeRunner:
    """Turn one natural-language request into a guarded multi-file workflow.

    `assistant` must expose `ask(prompt, **kwargs) -> {"reply": str, ...}`.
    The model is never allowed to choose shell commands or write outside root.
    """

    def __init__(self, assistant: Any, workspace: str | Path, *, max_files: int = 30,
                 max_file_bytes: int = 500_000):
        self.assistant = assistant
        self.root = Path(workspace).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_files = max(1, int(max_files))
        self.max_file_bytes = max(1024, int(max_file_bytes))

    def _inventory(self, limit: int = 160) -> str:
        ignored = {".git", ".venv", "venv", "__pycache__", "node_modules", ".tox"}
        paths = []
        for p in self.root.rglob("*"):
            if any(part in ignored for part in p.parts):
                continue
            if p.is_file():
                paths.append(p.relative_to(self.root).as_posix())
                if len(paths) >= limit:
                    break
        return "\n".join(paths) if paths else "(empty workspace)"

    def _safe_target(self, raw: str) -> Path:
        rel = Path(raw.strip())
        if not raw.strip() or rel.is_absolute() or ".." in rel.parts:
            raise TaskModeError(f"Unsafe or empty output path: {raw!r}")
        if any(part in {".git", ".venv", "node_modules"} for part in rel.parts):
            raise TaskModeError(f"Protected path is not writable: {raw!r}")
        target = (self.root / rel).resolve()
        if target != self.root and self.root not in target.parents:
            raise TaskModeError(f"Output escapes workspace: {raw!r}")
        # Refuse symlinked parents to avoid escaping the workspace at write time.
        cur = self.root
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise TaskModeError(f"Symlinked output directory is not allowed: {cur}")
        return target

    def _parse_files(self, response: str) -> list[tuple[str, str]]:
        blocks = _FILE_BLOCK.findall(response)
        if not blocks:
            raise TaskModeError("The model did not return any <file path=\"...\"> blocks.")
        if len(blocks) > self.max_files:
            raise TaskModeError(f"Model returned {len(blocks)} files; limit is {self.max_files}.")
        seen: set[str] = set()
        parsed = []
        for raw_path, content in blocks:
            target = self._safe_target(raw_path)
            rel = target.relative_to(self.root).as_posix()
            if rel in seen:
                raise TaskModeError(f"Duplicate output path: {rel}")
            seen.add(rel)
            content = content.strip("\n") + "\n"
            if len(content.encode("utf-8")) > self.max_file_bytes:
                raise TaskModeError(f"Generated file exceeds size limit: {rel}")
            parsed.append((rel, content))
        return parsed

    def _write_atomic(self, target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_name, target)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def run(self, request: str, *, run_tests: bool = False,
            max_new_tokens: int = 2048) -> dict[str, Any]:
        if not request.strip():
            raise ValueError("Task request cannot be empty.")
        plan_prompt = (
            "You are operating in Kaden Task Mode. Analyze the user's software task. "
            "Return a concise implementation plan, list assumptions and risks, and identify "
            "tests. Do not claim to have changed files.\n\nUSER TASK:\n" + request
        )
        plan_result = self.assistant.ask(plan_prompt, max_new_tokens=min(1200, max_new_tokens), temperature=0.2)
        plan = str(plan_result.get("reply", "")).strip()

        implement_prompt = (
            "Implement the user's task as a complete, coherent multi-file repository change. "
            "Use the existing project conventions and preserve working behavior. "
            "Return every changed or new text file using exactly this format, with no prose "
            "outside the blocks:\n<file path=\"relative/path\">\ncomplete file contents\n</file>\n"
            "Do not emit shell commands. Do not emit paths outside the workspace. Include tests "
            "for important behavior. Do not claim benchmark superiority without measured results.\n\n"
            f"WORKSPACE FILES:\n{self._inventory()}\n\n"
            f"IMPLEMENTATION PLAN:\n{plan}\n\nUSER TASK:\n{request}"
        )
        impl_result = self.assistant.ask(implement_prompt, max_new_tokens=max_new_tokens, temperature=0.15)
        response = str(impl_result.get("reply", ""))
        files = self._parse_files(response)

        results: list[FileResult] = []
        for rel, content in files:
            target = self._safe_target(rel)
            self._write_atomic(target, content)
            results.append(FileResult(rel, "written", f"{len(content.encode('utf-8'))} bytes"))

        # Static syntax validation is safe and does not execute generated modules.
        for rel, _ in files:
            if rel.endswith(".py"):
                try:
                    ast.parse((self.root / rel).read_text(encoding="utf-8"), filename=rel)
                    results.append(FileResult(rel, "syntax_ok", "Python AST parsed successfully"))
                except SyntaxError as exc:
                    results.append(FileResult(rel, "syntax_error", str(exc)))

        test_result: dict[str, Any] = {"status": "not_run", "reason": "run_tests=False"}
        if run_tests:
            # Fixed command only; no model-provided command or shell interpolation.
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"], cwd=self.root,
                capture_output=True, text=True, timeout=600,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            test_result = {
                "status": "passed" if proc.returncode == 0 else "failed",
                "returncode": proc.returncode,
                "stdout": proc.stdout[-12000:],
                "stderr": proc.stderr[-12000:],
            }
        return {
            "status": "completed" if all(r.status != "syntax_error" for r in results) else "needs_fixes",
            "plan": plan,
            "files": [asdict(r) for r in results],
            "tests": test_result,
            "workspace": str(self.root),
            "note": "Generated code is untrusted. Review changes before running or deploying them.",
        }
