"""End-to-end generative assistant loop with web search and file continuation."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from .continuation import WorkspaceContinuator
from .web_search import WebSearchEngine


SEARCH_TAG_RE = re.compile(r"<search>(.*?)</search>", re.IGNORECASE | re.DOTALL)


class CodeIntelligenceAssistant:
    """Connects a trained CodeIntelligenceModel + tokenizer to live web search and repo continuation."""

    def __init__(
        self,
        model,
        tokenizer,
        web_search: WebSearchEngine | None = None,
        workspace: str | Path | None = None,
        system_prompt: str = (
            "You are Code Intelligence 4B, a helpful software engineering and knowledge AI. "
            "When up-to-date facts are needed, emit <search>your query</search>. "
            "Cite retrieved URLs clearly and follow existing repository conventions."
        ),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.web_search = web_search or WebSearchEngine()
        self.continuator = WorkspaceContinuator(workspace) if workspace else None
        self.system_prompt = system_prompt
        self.history: list[tuple[str, str]] = []

    def _encode(self, text: str):
        import torch
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        device = next(self.model.parameters()).device
        return torch.tensor([ids], dtype=torch.long, device=device)

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def build_prompt(self, user_message: str, search_context: str = "", file_context: str = "") -> str:
        parts = [f"<|system|>{self.system_prompt}<|endofturn|>"]
        for role, content in self.history[-6:]:
            tag = "<|user|>" if role == "user" else "<|assistant|>"
            parts.append(f"{tag}{content}<|endofturn|>")
        if file_context:
            parts.append(file_context)
        if search_context:
            parts.append(search_context)
        parts.append(f"<|user|>{user_message}<|endofturn|><|assistant|>")
        return "\n".join(parts)

    def ask(
        self,
        user_message: str,
        enable_web_search: bool = True,
        max_search_rounds: int = 2,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """Generate a response, automatically resolving <search>...</search> tool calls."""
        search_context = ""
        file_context = ""
        if self.continuator is not None:
            matches = self.continuator.find_similar(user_message, top_k=2)
            if matches:
                file_context = "\n".join(
                    f"<|file|><|path|>{m.relative_path}\n{m.content[:1500]}" for m in matches
                )

        # Optional proactive search if user explicitly asks to search/browse
        if enable_web_search and re.search(r"\b(search|latest|today|202[5-9]|current|news|look up)\b", user_message, re.I):
            results = self.web_search.search(user_message, max_results=4)
            search_context = self.web_search.format_tool_context(user_message, results)

        all_sources = []
        reply = ""
        for _ in range(max_search_rounds + 1):
            prompt = self.build_prompt(user_message, search_context=search_context, file_context=file_context)
            input_ids = self._encode(prompt)
            # Keep prompt inside context window
            max_prompt = max(1, self.model.config.max_seq_len - max_new_tokens)
            if input_ids.shape[1] > max_prompt:
                input_ids = input_ids[:, -max_prompt:]
            eos_ids = []
            for tok in ("<|eos|>", "<|endofturn|>"):
                tid = self.tokenizer.tokenizer.token_to_id(tok) if hasattr(self.tokenizer, "tokenizer") else None
                if tid is not None:
                    eos_ids.append(tid)
            out_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_ids=eos_ids,
                use_kv_cache=True,
                on_token=(lambda tid: on_token(self._decode([tid]))) if on_token else None,
            )
            new_ids = out_ids[0, input_ids.shape[1]:].tolist()
            reply = self._decode(new_ids)

            match = SEARCH_TAG_RE.search(reply)
            if enable_web_search and match:
                q = match.group(1).strip()
                results = self.web_search.search(q, max_results=4)
                all_sources.extend(results)
                search_context += "\n" + self.web_search.format_tool_context(q, results)
                continue
            break

        self.history.append(("user", user_message))
        self.history.append(("assistant", reply))
        return {"reply": reply, "sources": all_sources}

    def run_task(
        self,
        user_request: str,
        workspace: str | Path | None = None,
        *,
        run_tests: bool = False,
        max_new_tokens: int = 2048,
    ) -> dict:
        """Run a guarded multi-file coding task in an explicit workspace."""
        from .task_mode import TaskModeRunner

        root = workspace or (self.continuator.root if self.continuator else None)
        if root is None:
            raise ValueError("Task Mode requires a workspace path.")
        return TaskModeRunner(self, root).run(
            user_request, run_tests=run_tests, max_new_tokens=max_new_tokens
        )
