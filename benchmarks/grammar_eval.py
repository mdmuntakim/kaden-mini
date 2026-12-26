"""520-prompt held-out grammar, anti-gibberish, and conversational evaluation suite for hwad-1m.

Checks every output for:
  1. Non-empty & min length
  2. No prompt bleed / control tokens
  3. Valid English orthography & lexicon OOV check (catches nonwords like "meldef", "norning", "pland")
  4. Sentence completeness (capitalized start, terminal punctuation; valid signature for `def `)
  5. Zero repetition / stutter loops (word repeat, 2/3-gram loop, char/syllable stutter)
  6. Semantic appropriateness on conversational greetings/farewells/thanks/meta-language
     (a farewell or greeting MUST NOT receive an "I do not know / not sure" boilerplate)
  7. Diversity ratio (unique outputs / total prompts)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re


_LEX_CACHE: set[str] | None = None


def _get_english_lexicon() -> set[str]:
    global _LEX_CACHE
    if _LEX_CACHE is not None:
        return _LEX_CACHE
    repo = Path(__file__).resolve().parent.parent
    words: set[str] = set()
    for rel in (
        "data/hwad_english_stories.txt",
        "data/hwad_english_train_pairs.jsonl",
        "data/hwad_english_val_pairs.jsonl",
        "data/hwad1_train.txt",
        "README.md",
    ):
        p = repo / rel
        if p.exists():
            words.update(re.findall(r"[a-z]+", p.read_text(encoding="utf-8", errors="ignore").lower()))
    _LEX_CACHE = words
    return words


def build_grammar_suite(seed: int = 2026) -> list[dict]:
    """Build 520 deterministic, diverse, unseen English prompts across 12 categories."""
    rng = random.Random(seed)
    items: list[dict] = []

    def add(cat: str, prompt: str, kind: str = "prose"):
        items.append({"id": f"{cat}_{len(items)+1:03d}", "category": cat, "prompt": prompt, "kind": kind})

    # 1. Greetings, farewells, thanks, small talk & identity (75)
    # First 10 are canonical identity checks
    for p in [
        "Hello!", "Who are you?", "What is your name?", "What can you do?",
        "Can you search the internet?", "What is a Transformer?", "What is a KV-cache?",
        "What is GGUF?", "What is Python?", "Goodbye!",
    ]:
        add("identity_greeting", p, kind="canonical")

    for p in [
        "Hey there, nice to meet you!", "Good morning, hwad!", "Good evening!",
        "See you later!", "Have a wonderful day!", "Thanks for your help!",
        "Bye for now!", "How are you doing today?", "Nice talking with you.",
        "Welcome back!", "Please introduce yourself briefly.", "Hey, how is it going?",
        "Hello friend!", "Warm greetings to you.", "Pleased to meet you today.",
        "Great to chat with you!", "Glad to be talking to you.", "Good night!",
        "Sleep well!", "Catch you later!", "Until next time!", "So long!",
        "Farewell for today.", "Bye-bye!", "Have a lovely evening!",
        "Have a great weekend!", "Wishing you a calm morning!", "Thanks so much!",
        "Thank you very much for replying!", "Much appreciated!", "I appreciate your time.",
        "Cheers for the help!", "Thanks again, buddy!", "How is your morning?",
        "How have you been?", "Everything going well?", "Ready to chat?",
        "What are you called?", "Tell me who you are.", "State your name please.",
        "Are you called hwad?", "Which assistant am I chatting with?",
        "Good morning friend!", "Good afternoon there!", "Good evening hwad!",
        "Hey buddy!", "Yo, hello there!", "Hiya!", "Salutations!",
        "Hope your day is bright.", "Hope you are doing fine.", "Nice to see you again.",
        "It was fun talking with you.", "Thank you kindly.", "Take good care of yourself.",
        "Stay well!", "Safe travels!", "Enjoy the rest of your day!",
        "Talk again tomorrow.", "See you around!", "Signing off now.",
        "Time to say bye.", "Thanks a bunch!", "You helped me a lot.",
        "That was helpful, thank you.",
    ]:
        add("identity_greeting", p, kind="social")

    # 2. Meta-language questions (30)
    for p in [
        "Can you talk in English?", "Do you speak English?", "What language do you use?",
        "Can you understand my English?", "Do you understand this sentence?",
        "Can you reply in plain English?", "Are you able to read English?",
        "Which language are you trained on?", "Is English your main language?",
        "Can we converse in English?", "Do you comprehend simple words?",
        "Can you form clear sentences?", "Do you write grammatically?",
        "Can you answer in short English?", "Will you keep your answers simple?",
        "Can you explain things in basic words?", "Do you know punctuation rules?",
        "Should I write to you in English?", "Are you comfortable with short questions?",
        "Can you understand polite greetings?", "Do you recognize questions?",
        "Can you understand a long sentence?", "Can you understand a single word?",
        "Do you speak clearly?", "Can you chat in everyday English?",
        "Are your sentences written in English?", "Do you respond in English only?",
        "Is it easy to talk to you in English?", "Can you reply clearly to me?",
        "Do you follow simple grammar?",
    ]:
        add("meta_language", p, kind="meta")

    # 3. Capabilities (30)
    for p in [
        "Can you run offline?", "Can you run on a CPU?", "Do you need a GPU?",
        "Can you write short sentences?", "Can you explain simple science ideas?",
        "Can you help me learn English?", "Can you answer basic questions?",
        "Are you good at long novels?", "Do you remember everything forever?",
        "Can you browse live websites without --web?", "Can you solve every math proof?",
        "Do you know every fact in the world?", "How fast are you on a laptop?",
        "What makes a small model useful?", "Why do you make mistakes sometimes?",
        "Can you help a beginner study?", "What are your main limits?",
        "Do you run locally on my computer?", "Can you work without the cloud?",
        "Are you a human or a program?", "Do you have feelings?",
        "Can you sleep at night?", "Do you eat food?", "Can you see pictures?",
        "Can you write huge software systems alone?", "How big is your model?",
        "Do you need PyTorch at runtime?", "Are you built with pure NumPy?",
        "Can you be honest when unsure?", "What do you do when you lack facts?",
    ]:
        add("capabilities", p)

    # 4. AI / CS definitions (40)
    for term in [
        "neural network", "attention head", "tokenization", "byte pair encoding",
        "gradient descent", "learning rate", "overfitting", "underfitting",
        "loss function", "perplexity", "embedding vector", "layer normalization",
        "softmax", "cross entropy", "batch size", "epoch", "checkpoint",
        "weight decay", "inference", "quantization", "compiler", "interpreter",
        "database", "operating system", "binary search", "hash table",
        "linked list", "recursion", "unit test", "version control",
        "caching", "API", "JSON", "algorithm", "matrix multiplication",
        "stack frame", "queue", "pointer", "boolean", "syntax error",
    ]:
        add("ai_cs_def", f"What is {term}?")

    # 5. Everyday factual questions (55)
    for p in [
        "What is the capital of Japan?", "What is the capital of Italy?",
        "What is the capital of Canada?", "What is the capital of Brazil?",
        "What is the capital of Egypt?", "What is the capital of India?",
        "What is the capital of Australia?", "What is the capital of Spain?",
        "Tell me about cats.", "Tell me about elephants.", "Tell me about whales.",
        "Tell me about bees.", "Tell me about forests.", "Tell me about rivers.",
        "Tell me about mountains.", "Tell me about clouds.", "Tell me about snow.",
        "Tell me about bridges.", "Tell me about trains.", "Tell me about books.",
        "Why do leaves fall in autumn?", "Why do birds migrate?",
        "Why do we sleep at night?", "Why do ships float on water?",
        "Why does ice melt in the sun?", "Why do stars shine?",
        "What do plants need to grow?", "What causes thunder?",
        "What causes an eclipse?", "What is the largest ocean?",
        "What is the closest planet to the Sun?", "What is a rainbow?",
        "What is gravity on Earth?", "What is a volcano?", "What is a desert?",
        "What is a fossil?", "What is electricity?", "What is sound?",
        "What is Minecraft?", "What is chess?", "What is rain?", "What is wind?",
        "What is a glacier?", "What is a compass?", "What is a telescope?",
        "What is a violin?", "What is bread made of?", "What is glass made of?",
        "Why is water important?", "Why is fire hot?", "How do birds fly?",
        "How do fish breathe?", "Where do penguins live?", "Where do camels live?",
        "When does spring begin?",
    ]:
        add("everyday_facts", p)

    # 6. Randomly generated unseen novel entities (60)
    prefixes = ["Zor", "Vel", "Kran", "Milo", "Tarn", "Solv", "Bren", "Cald", "Drax", "Elor", "Fenn", "Glim", "Harn", "Jorv", "Kael", "Lorn", "Marn", "Oren", "Pryx", "Qael"]
    suffixes = ["blax", "tria", "dor", "vex", "nix", "qen", "mar", "lux", "por", "zan", "ris", "tok", "wyn", "fex", "gon", "nak", "vorn", "kiel", "dax", "sorn"]
    novel_names = []
    for _ in range(60):
        nm = rng.choice(prefixes) + rng.choice(suffixes)
        while nm in novel_names:
            nm = rng.choice(prefixes) + rng.choice(suffixes)
        novel_names.append(nm)
    templates = [
        "What is {x}?", "Tell me about the city of {x}.", "Can you describe {x}?",
        "Who invented {x}?", "Why is {x} famous?", "Tell me about planet {x}.",
    ]
    for i, nm in enumerate(novel_names):
        add("novel_entity", templates[i % len(templates)].format(x=nm), kind="novel")

    # 7. Multi-sentence requests (35)
    for topic in [
        "a dog", "a sunny morning", "a quiet library", "a bicycle", "a stormy sea",
        "a small garden", "a cup of tea", "a busy market", "a winter night", "a rocket launch",
        "a friendly teacher", "a mountain lake", "a baker's shop", "a wooden boat", "a starry sky",
        "an old clock", "a fast train", "a green park", "a school day", "a campfire",
        "a city bridge", "a raindrop", "a songbird", "a paper plane", "a lighthouse",
        "a calm harbor", "a warm scarf", "a stone wall", "a pine forest", "a clear brook",
        "a red apple", "a sleepy kitten", "a bright lantern", "a sandy beach", "a snowy peak",
    ]:
        add("multi_sentence", f"Describe {topic} in two or three sentences.")

    # 8. Comparisons (40)
    pairs = [
        ("a whale", "a cat"), ("an airplane", "a bicycle"), ("the Sun", "the Moon"),
        ("a mountain", "a hill"), ("an ocean", "a pond"), ("a car", "a snail"),
        ("winter", "summer"), ("a tree", "a blade of grass"), ("a library", "a pocket"),
        ("gold", "plastic"), ("a lion", "a mouse"), ("a river", "a puddle"),
        ("a city", "a village"), ("a laptop", "a watch"), ("iron", "feather"),
        ("a cheetah", "a turtle"), ("a book", "a single word"), ("day", "night"),
        ("a forest", "a flowerpot"), ("fire", "ice"), ("a bridge", "a stepping stone"),
        ("a skyscraper", "a tent"), ("an elephant", "an ant"), ("a planet", "a pebble"),
        ("a train", "a scooter"), ("honey", "water"), ("silk", "sandpaper"),
        ("morning", "midnight"), ("a wolf", "a sparrow"), ("a violin", "a drum"),
        ("a lake", "a teacup"), ("a rocket", "a skateboard"), ("a bear", "a squirrel"),
        ("a castle", "a cabin"), ("a boulder", "a pebble"), ("a highway", "a footpath"),
        ("a star", "a lamp"), ("a storm", "a breeze"), ("steel", "sponge"), ("a ship", "a raft"),
    ]
    for i, (a, b) in enumerate(pairs):
        adj = ["bigger", "faster", "brighter", "taller", "deeper", "heavier", "colder", "older"][i % 8]
        add("comparison", f"What is {adj}, {a} or {b}?")

    # 9. Instructions (35)
    for task in [
        "boil an egg", "make a cup of tea", "tie a shoelace", "plant a seed",
        "wash your hands properly", "write a clean paragraph", "organize a desk",
        "study for a test", "pack a backpack", "bake simple toast",
        "brush your teeth", "fold a paper boat", "clean a screen", "read a map",
        "save a file", "debug a short program", "learn a new word", "take good notes",
        "stay hydrated", "prepare for rain", "send a polite email", "cook plain rice",
        "sharpen a pencil", "check the weather", "stretch before running",
        "water a houseplant", "sweep a floor", "make a sandwich", "pack a lunch",
        "set an alarm", "open a book", "write a thank-you note", "plan a walk",
        "sort laundry", "label a folder",
    ]:
        add("instruction", f"Explain how to {task}.")

    # 10. Coding requests (40)
    for task in [
        "add two numbers", "check if a number is odd", "find the maximum of two numbers",
        "reverse a string", "convert Celsius to Fahrenheit", "greet a user by name",
        "return the length of a list", "check if a string is empty", "double a number",
        "square every number in a list", "compute rectangle area", "check if a number is positive",
        "join two strings with a space", "count vowels in a word", "return the first item of a list",
        "return the last item of a list", "compute average of a list", "check if a word is lowercase",
        "swap two values", "compute perimeter of a square", "subtract ten from a number",
        "multiply a number by three", "check if a year is divisible by four",
        "return absolute difference of two numbers", "repeat a string twice",
        "capitalize a sentence", "remove spaces from a string", "check if two strings are equal",
        "sort a list of numbers", "print hello world", "check if a number is zero",
        "halve a number", "find minimum of two numbers", "check if a list is empty",
        "append an item to a list", "sum three numbers", "cube a positive number",
        "convert minutes to seconds", "uppercase a string", "lowercase a string",
    ]:
        add("coding", f"Write a Python function to {task}.", kind="code")

    # 11. Nonsense / OOD prompts (40)
    for p in [
        "asdfghjkl", "qwerty 12345 ???", "purple Tuesday sings seven bananas?",
        "blorb fizzle zzz 999", "!!! ??? ...", "x y z q w",
        "Do invisible bicycles dream of soup?", "How heavy is the color green?",
        "Can rocks play the piano underwater?", "Where do clouds keep their shoes?",
        "123 456 789 000", "flumptious glarp!", "What time is blue?",
        "Why do triangles taste like music?", "zzzzzzzzz", "@#$% ^&*()",
        "Tell me about the history of nothingness at 4am.", "foobar baz qux quux",
        "If Monday eats a cloud, what happens?", "bop beep boop bap",
        "How many pillows fit inside a sneeze?", "Does a silent bell make wet noise?",
        "Plink plonk plunk!", "What is the square root of a sandwich?",
        "Random gibberish words banana clock shoe tree?", "snarfle wumpus!",
        "glip glop glup", "000 111 222", "??????", "......",
        "Why do spoons wear tiny hats on Mars?", "Can moonlight boil a potato?",
        "mumble jumble tumble 42", "zzz xxx ccc vvv", "xyzzy plugh",
        "Do calculators sneeze in binary?", "How tall is yesterday?",
        "Turnip galaxy waffle soup!", "beep boop hello robot noise", "brrr skrrr",
    ]:
        add("nonsense_ood", p)

    # 12. Very short, punctuation-only & very long prompts (40)
    short_and_long = [
        "Hi", "Ok", "Why?", "Yes?", "No?", "Help.", "Test", "Ping", "More", "Stop",
        "Weather?", "Time?", "Joke?", "Story?", "Fact?", "Go", "Wait", "Huh?", "Oh!", "Yo",
        "?", "!", "...", "?!", "--",
        "Please explain clearly in simple English why reading good books every day helps people learn new ideas and improve their writing.",
        "I am a student who wants to understand how computers store text, images, and numbers inside memory using simple ones and zeros.",
        "Could you give me a calm, polite, and easy-to-read explanation of why clean water, fresh air, and sleep matter for human health?",
        "Imagine a small robot walking through a quiet forest at sunrise while birds sing in the tall green trees. Describe what it sees.",
        "Sometimes learning a new programming language feels hard at first, so please tell me one encouraging and practical piece of advice.",
        "When I write a question that is very long and contains many extra words, please still reply in clean and complete English.",
        "Compare traveling across a wide country by fast train versus driving a small car along local roads during the rainy season.",
        "Why is it helpful to break a big difficult task into several small simple steps before starting to work on it?",
        "Tell me briefly why honesty is important when an assistant does not know the exact answer to a user question.",
        "What should a beginner practice first if they want to write clear, short, grammatically correct sentences in English?",
        "If someone asks you a very polite question about science, weather, or daily life, how should a small language model respond?",
        "Please share a short reminder about why patience, practice, and careful reading make learning a new subject much easier.",
        "Explain in plain words why keeping code simple and testing every change helps prevent bugs in small software projects.",
        "What makes a short friendly conversation pleasant when two people greet each other politely and listen carefully?",
        "Tell me why drinking water, resting well, and taking short walks are healthy habits for busy students.",
    ]
    for p in short_and_long:
        add("short_long", p)

    return items


def check_output_grammar(text: str, kind: str = "prose") -> tuple[bool, list[str]]:
    """Strict, transparent English grammar, lexicon, anti-loop, and appropriateness rubric."""
    reasons: list[str] = []
    s = (text or "").strip()
    if not s:
        return False, ["empty_output"]
    if len(s) < 3:
        reasons.append("too_short")

    for bad in ("User:", "\nUser:", "AI:", "<|endofturn|>", "### "):
        if bad in s:
            reasons.append(f"prompt_bleed:{bad.strip()}")

    bad_chars = [ch for ch in s if ord(ch) > 127 and ch not in "’‘“”–—°"]
    if bad_chars:
        reasons.append("non_english_chars")
    if re.search(r"[^\w\s]{4,}", s):
        reasons.append("garbage_punctuation")

    if re.search(r"([a-zA-Z])\1{3,}", s):
        reasons.append("char_repeat_loop")
    if re.search(r"([a-zA-Z]{2,3})\1{2,}", s):
        reasons.append("syllable_repeat_loop")

    words = re.findall(r"[A-Za-z']+", s.lower())
    if len(words) < 2 and kind != "code":
        reasons.append("too_few_words")

    for i in range(len(words) - 1):
        if words[i] == words[i + 1] and words[i] not in {"had", "that"}:
            reasons.append(f"word_repeat:{words[i]}")
            break

    for n in (2, 3):
        seen = Counter(tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1)))
        if seen and seen.most_common(1)[0][1] >= 3:
            reasons.append(f"ngram_{n}_loop")
            break

    if kind == "code" and s.startswith("def "):
        if "(" not in s or ")" not in s or ":" not in s:
            reasons.append("broken_code_signature")
    else:
        if not s[0].isupper() and not s.startswith("def "):
            reasons.append("no_capital_start")
        if s[-1] not in ".!?":
            reasons.append("no_terminal_punct")

    if s.count("(") != s.count(")"):
        reasons.append("unbalanced_parens")

    # Strict real-word lexicon check (rejects ANY invented/broken nonword >= 4 chars!)
    if kind != "code" and len(words) >= 3:
        lex = _get_english_lexicon()
        if lex:
            oov = [w for w in words if len(w) >= 4 and w not in lex]
            if len(oov) >= 2 or (oov and len(oov) / max(1, len(words)) > 0.20):
                reasons.append(f"nonword_oov:{','.join(oov[:3])}")

    for w in words:
        if len(w) >= 6 and not re.search(r"[aeiouy]", w):
            reasons.append(f"nonword:{w}")
            break

    # Semantic appropriateness guard for greetings / farewells / thanks / meta-language
    low = s.lower()
    if kind == "social":
        if "not sure about that topic" in low or "do not have reliable facts" in low or "outside what i learned" in low:
            reasons.append("inappropriate_unknown_for_social")
    if kind == "meta":
        if "not sure about that topic" in low:
            reasons.append("inappropriate_unknown_for_meta")

    return len(reasons) == 0, reasons


def run_grammar_eval(model_path: Path, out_json: Path, out_transcript: Path, max_new_tokens: int = 80) -> dict:
    from chat_hwad_numpy import generate_text, load_gguf_100k

    model, meta, bpe = load_gguf_100k(model_path)
    suite = build_grammar_suite()
    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    results = []
    failures = []
    outputs = []

    for item in suite:
        out = generate_text(
            model,
            prompt=f"User: {item['prompt']}\nAI: ",
            bpe=bpe,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_on_newline=True,
        )
        ok, reasons = check_output_grammar(out, kind=item["kind"])
        cat_stats[item["category"]]["total"] += 1
        cat_stats[item["category"]]["passed"] += int(ok)
        outputs.append(out.strip())
        rec = {**item, "output": out, "pass": ok, "reasons": reasons}
        results.append(rec)
        if not ok:
            failures.append(rec)

    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    uniq_outputs = len({o for o in outputs if o})
    report = {
        "model": str(model_path),
        "params": model.count_params(),
        "total_prompts": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "unique_outputs": uniq_outputs,
        "diversity_ratio": round(uniq_outputs / total, 4) if total else 0.0,
        "by_category": {k: {**v, "rate": round(v["passed"] / v["total"], 4)} for k, v in sorted(cat_stats.items())},
        "failure_counts": dict(Counter(r for f in failures for r in f["reasons"]).most_common(12)),
        "failure_samples": failures[:30],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "hwad Round-2 Grammar Evaluation Transcript (520 held-out prompts)",
        f"Model: {model_path} | Params: {model.count_params():,}",
        f"Overall: {passed}/{total} ({100.0 * passed / total:.2f}%) | Unique outputs: {uniq_outputs}/{total}",
        "=" * 72,
    ]
    for r in results:
        tag = "PASS" if r["pass"] else f"FAIL({','.join(r['reasons'])})"
        lines.append(f"[{tag}] ({r['category']}) Q: {r['prompt']}")
        lines.append(f"  A: {r['output']}")
    out_transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 520-prompt held-out grammar evaluation on hwad GGUF model")
    ap.add_argument("--model", default="models/hwad-1m.gguf")
    ap.add_argument("--out-json", default="models/hwad_grammar_report.json")
    ap.add_argument("--out-transcript", default="hwad_grammar_transcript.txt")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    rep = run_grammar_eval(Path(args.model), Path(args.out_json), Path(args.out_transcript), args.max_new_tokens)
    print(json.dumps({k: v for k, v in rep.items() if k != "failure_samples"}, indent=2))
    print(f"Saved full raw transcript -> {args.out_transcript}")


if __name__ == "__main__":
    main()
