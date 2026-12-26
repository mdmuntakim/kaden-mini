"""One-command live verification runner for hwad auto-web search (no --web flag required).

Run on any networked host:
    python3 scripts/live_web_verify.py
Writes full raw transcript with UTC timestamps to `web_verification_transcript.txt`.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from agent.web_search import WebSearchEngine
from chat_hwad_numpy import handle_prompt, load_gguf_100k


QUERIES = [
    "Who created Python?",
    "What is the capital of France?",
    "latest Python version",
    "What is Minecraft?",
    "What is Free Fire?",
    "Why is the sky blue?",
    "What is Zorblax?",
    "What is the weather in London?",
    "Who won the 2022 FIFA World Cup?",
    "What is the latest Python release?",
    "Hello!",
    "What is 15% of 240?",
]


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    model, meta, bpe = load_gguf_100k(repo / "models" / "hwad-1m.gguf")
    engine = WebSearchEngine(backend="auto", timeout=8.0, cache_dir=repo / ".cache" / "hwad_web")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        f"hwad Live Auto-Web Verification Transcript ({ts})",
        f"Model: models/hwad-1m.gguf | Params: {model.count_params():,} | Mode: auto (NO --web flag)",
        "=" * 72,
    ]

    for q in QUERIES:
        dec, out = handle_prompt(q, model=model, bpe=bpe, engine=engine, max_new_tokens=64, temperature=0.0)
        lines.append(f"\n>>> Q: {q}")
        lines.append(out)
        if engine.last_errors:
            lines.append(f"[Diagnostics] errors={engine.last_errors[:3]}")

    # Offline / --no-web test
    dec_off, out_off = handle_prompt("What is Minecraft?", model=model, bpe=bpe, engine=None, max_new_tokens=64, temperature=0.0)
    lines.append("\n>>> Q (OFFLINE / --no-web): What is Minecraft?")
    lines.append(out_off)

    out_fp = repo / "web_verification_transcript.txt"
    out_fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved transcript -> {out_fp} ({len(QUERIES)+1} queries)")


if __name__ == "__main__":
    main()
