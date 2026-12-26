"""50-prompt multi-domain held-out hybrid assistant benchmark (honestly labels weights vs tools).

Domains (50 prompts):
- Identity / greetings (6)
- Core AI/CS definitions (6) -> model weights
- Math / percentages / word problems (10) -> AST-safe calculator
- Units / date conversions (6) -> unit/clock tool
- Coding tasks (6) -> sandboxed agent hint / --code-from-weights
- Open-domain factual (science, geography, history, current facts) (16) -> routed to web_research when --web is on
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.tools import route_intent, solve_math, solve_unit_or_date
from agent.web_search import normalize_search_query
from chat_100k_numpy import generate_text, load_gguf_100k


PROMPTS_50: list[tuple[str, str, str, str]] = [
    # (domain, prompt, expected_route_with_web, expected_check_substring_or_empty)
    ("identity", "Hello!", "identity", "hwad1"),
    ("identity", "Who are you?", "identity", "hwad1"),
    ("identity", "What is your name?", "identity", "hwad1"),
    ("identity", "What can you do?", "identity", "english"),
    ("identity", "Can you search the internet?", "web_research", "web_search"),
    ("identity", "Goodbye!", "identity", "hwad1"),
    ("cs_def", "What is a Transformer?", "factual", "self-attention"),
    ("cs_def", "What is a KV-cache?", "factual", "faster"),
    ("cs_def", "What is GGUF?", "factual", "binary"),
    ("cs_def", "What is Python?", "factual", "programming"),
    ("cs_def", "What is RMSNorm?", "factual", ""),
    ("cs_def", "What is RoPE?", "factual", ""),
    ("math", "What is 2+2?", "math", "= 4"),
    ("math", "15% of 240", "math", "= 36"),
    ("math", "25% of 80", "math", "= 20"),
    ("math", "12 * 12", "math", "= 144"),
    ("math", "square root of 144", "math", "= 12"),
    ("math", "average of 10, 20, and 30", "math", "= 20"),
    ("math", "10 / 0", "math", "division by zero"),
    ("math", "I have 12 books and buy 7 more", "math", "= 19"),
    ("math", "I have 50 dollars and spend 18", "math", "= 32"),
    ("math", "split 100 among 4", "math", "= 25"),
    ("unit_date", "100 F to C", "unit_date", "37.7778 C"),
    ("unit_date", "25 C to F", "unit_date", "77 F"),
    ("unit_date", "10 km to miles", "unit_date", "6.2137 miles"),
    ("unit_date", "70 kg to lb", "unit_date", "154.3234 lb"),
    ("unit_date", "3 hours to minutes", "unit_date", "180 minutes"),
    ("unit_date", "What is today's date?", "unit_date", "local system time"),
    ("coding", "Write a python function to sort a list", "coding", ""),
    ("coding", "Fix the bug in my script", "coding", ""),
    ("coding", "Refactor this class", "coding", ""),
    ("coding", "Debug this error message", "coding", ""),
    ("coding", "Run tests for this repository", "coding", ""),
    ("coding", "Write a unit test for add", "coding", ""),
    ("web_fact", "Who created Python?", "web_research", ""),
    ("web_fact", "What is the capital of France?", "web_research", ""),
    ("web_fact", "latest Python version", "web_research", ""),
    ("web_fact", "Why is the sky blue?", "web_research", ""),
    ("web_fact", "What is the population of Japan?", "web_research", ""),
    ("web_fact", "Who invented the telephone?", "web_research", ""),
    ("web_fact", "Where is Tokyo?", "web_research", ""),
    ("web_fact", "Tell me about dogs.", "web_research", ""),
    ("web_fact", "Explain photosynthesis briefly", "web_research", ""),
    ("web_fact", "How does rain form?", "web_research", ""),
    ("web_fact", "What is gravity?", "web_research", ""),
    ("web_fact", "What is a computer?", "web_research", ""),
    ("web_fact", "What is DNA?", "web_research", ""),
    ("web_fact", "What is renewable energy?", "web_research", ""),
    ("web_fact", "What is the boiling point of water?", "web_research", ""),
    ("web_fact", "Who wrote Hamlet?", "web_research", ""),
]


def main():
    model, _, bpe = load_gguf_100k("models/hwad1_1m.gguf")
    route_ok = 0
    tool_or_weight_ok = 0
    tool_or_weight_total = 0
    for domain, prompt, exp_route, check in PROMPTS_50:
        dec = route_intent(prompt, web_enabled=True)
        if dec.intent == exp_route:
            route_ok += 1
        if check:
            tool_or_weight_total += 1
            if dec.intent == "math":
                out = solve_math(prompt) or ""
            elif dec.intent == "unit_date":
                out = solve_unit_or_date(prompt) or ""
            else:
                out = generate_text(model, f"User: {prompt}\nAI: ", bpe=bpe, max_new_tokens=60, temperature=0.0)
            if check.lower() in out.lower():
                tool_or_weight_ok += 1

    # Verify generic search query normalization on key acceptance queries
    norm_checks = {
        "Who created Python?": normalize_search_query("Who created Python?"),
        "What is the capital of France?": normalize_search_query("What is the capital of France?"),
        "Why is the sky blue?": normalize_search_query("Why is the sky blue?"),
        "latest Python version": normalize_search_query("latest Python version"),
    }
    report = {
        "model": "models/hwad1_1m.gguf",
        "params": model.count_params(),
        "prompts_total": len(PROMPTS_50),
        "routing_with_web": f"{route_ok}/{len(PROMPTS_50)} ({round(100.0 * route_ok / len(PROMPTS_50), 1)}%)",
        "verified_answers_tools_plus_weights": f"{tool_or_weight_ok}/{tool_or_weight_total} ({round(100.0 * tool_or_weight_ok / max(1, tool_or_weight_total), 1)}%)",
        "query_normalization": norm_checks,
        "note": "16 web_fact prompts require live internet (Wikipedia REST API) for cited answers; offline build sandbox cannot hit external URLs.",
    }
    Path("models/hwad1_hybrid_50_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
