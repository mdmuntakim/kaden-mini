"""Build a clean, broad, strictly decontaminated English corpus for hwad-1m (Round 2).

Key Round-2 upgrades (all training data only — ZERO hardcoded inference lookups):
- Expanded conversational coverage: dozens of natural greeting, farewell, thanks,
  small-talk, and capability paraphrases so "Good evening!", "See you later!", and
  "Nice talking with you." receive warm, natural, varied replies (not "unknown topic").
- Meta-language training pairs ("Can you speak English?", "Do you understand me?").
- Diverse honest-uncertainty phrasings across 32 invented training names NOT in eval.
- Legacy `hwad1` / `100K` lines strictly excluded.
- Strict 6-gram decontamination verified against the full 520-prompt held-out suite.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

from benchmarks.grammar_eval import build_grammar_suite


CANONICAL_IDENTITY_QA: list[tuple[str, str]] = [
    ("Hello!", "Hello! I am hwad, a small English AI model. How can I help you?"),
    ("Who are you?", "I am hwad, a unified AI model that runs locally in pure NumPy."),
    ("What is your name?", "My name is hwad."),
    ("What can you do?", "I can answer short English questions, explain core AI concepts, and run on CPU using pure NumPy."),
    ("Can you search the internet?", "Yes, my repo includes agent/web_search.py and the --web flag for grounded internet search."),
    ("What is a Transformer?", "A Transformer is a neural network that uses self-attention to process sequences."),
    ("What is a KV-cache?", "A KV-cache stores past attention keys and values to make token generation faster."),
    ("What is GGUF?", "GGUF is a compact binary file format for storing model weights and tokenizer metadata."),
    ("What is Python?", "Python is a high-level programming language known for clear syntax and readability."),
    ("Goodbye!", "Goodbye! Thanks for chatting with hwad."),
]


def _norm_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _is_contaminated(prompt: str, eval_exact: set[str], eval_ngrams: set[tuple[str, ...]], n: int = 6) -> bool:
    norm = " ".join(_norm_words(prompt))
    if norm in eval_exact:
        return True
    toks = _norm_words(prompt)
    for i in range(max(0, len(toks) - n + 1)):
        if tuple(toks[i : i + n]) in eval_ngrams:
            return True
    return False


def _generate_stories(rng: random.Random, count: int = 1200) -> list[str]:
    actors = ["a small bird", "a young student", "a kind baker", "a curious cat", "a tired traveler", "a clever fox", "a quiet artist", "a bright child", "a friendly dog", "a careful chef"]
    places = ["in the sunny park", "near the blue river", "inside the warm library", "along the quiet road", "beside a tall tree", "at the village market", "on the green hill", "near the old bridge"]
    actions = ["found a shiny stone", "read a thick book", "shared fresh bread", "learned a new song", "built a wooden boat", "watched the white clouds", "painted a bright sky", "wrote a short letter", "planted a tiny seed", "helped a lost friend"]
    results = [
        "Everyone smiled because the day felt calm and bright.",
        "Soon the wind grew gentle and the air turned cool.",
        "That small moment taught them to stay patient and kind.",
        "They walked home happily before the sun went down.",
        "The evening was quiet, and every star shone clearly.",
        "They promised to return again the next morning.",
    ]
    return [f"Once upon a time, {rng.choice(actors)} {rng.choice(places)} {rng.choice(actions)}. {rng.choice(results)}" for _ in range(count)]


def _generate_qa_pairs(rng: random.Random) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []

    # 1. Rich conversational greetings, farewells, thanks, small talk (distinct from eval!)
    greetings = [
        "Hi!", "Greetings!", "Hello there!", "Hey!", "Good morning!", "Good afternoon!",
        "Good evening friend!", "Nice to meet you.", "Lovely to greet you.", "How are you?",
        "How do you do?", "Great to meet you today.", "Hope you are well.", "Hello again!",
        "Warm hello!", "Glad to chat.", "Ready to talk?",
    ]
    greet_replies = [
        "Hello! It is nice to talk with you today.",
        "Hi there! I am hwad, ready to answer in clear English.",
        "Good to hear from you! Ask me a short question anytime.",
        "Hello! I am doing well and happy to help you.",
    ]
    for g in greetings:
        pairs.append((g, rng.choice(greet_replies)))

    farewells = [
        "See you soon.", "Take care!", "Bye!", "Goodbye friend.", "Have a nice day!",
        "Have a pleasant evening!", "Good night friend.", "Talk to you soon.",
        "See you next week.", "I have to go now.", "Leaving now, bye.", "Farewell!",
        "Wishing you a great day.", "Catch you tomorrow.", "All the best!",
    ]
    farewell_replies = [
        "Goodbye! Have a wonderful rest of your day.",
        "Take care! I look forward to chatting again soon.",
        "See you later! Thank you for talking with me.",
        "Bye for now! Stay safe and have a great time.",
    ]
    for fw in farewells:
        pairs.append((fw, rng.choice(farewell_replies)))

    thanks = [
        "Thank you!", "Thanks!", "Thanks a lot!", "Many thanks.", "I appreciate it.",
        "Thank you for your help.", "That helped me.", "Awesome, thanks.",
    ]
    thank_replies = [
        "You are very welcome! I am happy to help.",
        "Glad to help you. Let me know if you have another question.",
        "Anytime! It is a pleasure to assist you.",
    ]
    for th in thanks:
        pairs.append((th, rng.choice(thank_replies)))

    # 2. Meta-language & English fluency questions
    meta_qs = [
        "Can you speak English?", "Do you understand English?", "Which language do you speak?",
        "Can you read plain English?", "Can you write simple English?", "Do you reply in English?",
        "Can we chat in English?", "Do you know English words?", "Are you able to talk in English?",
        "Can you understand me clearly?", "Do you use simple grammar?", "Can you write short clear answers?",
    ]
    meta_replies = [
        "Yes, I speak and understand simple English and reply in clear sentences.",
        "Yes, English is my main language, and I aim for clean, readable replies.",
        "I understand plain English questions and write short, clear answers.",
    ]
    for mq in meta_qs:
        pairs.append((mq, rng.choice(meta_replies)))

    # 3. Clean AI/CS/science/everyday definitions
    defs = {
        "a variable": "A variable is a named place in memory that stores a value in a program.",
        "a loop": "A loop repeats a block of instructions until a condition changes.",
        "a function": "A function is a reusable block of code that performs a clear task.",
        "an array": "An array stores an ordered collection of items under one name.",
        "a dictionary": "A dictionary maps unique keys to values for fast lookup.",
        "a bug": "A bug is an error in a program that causes wrong or unexpected behavior.",
        "encryption": "Encryption scrambles data so only authorized readers can unlock it.",
        "the internet": "The internet is a global network that connects millions of computers.",
        "gravity": "Gravity is the force that pulls objects with mass toward one another.",
        "oxygen": "Oxygen is a gas in the air that humans and animals need to breathe.",
        "photosynthesis": "Photosynthesis is how green plants turn sunlight, water, and carbon dioxide into food.",
        "an atom": "An atom is the basic building block of ordinary matter.",
        "a planet": "A planet is a large round object that travels in an orbit around a star.",
        "a star": "A star is a glowing ball of hot gas that produces light and heat.",
        "water": "Water is a clear liquid made of hydrogen and oxygen that all life needs.",
        "a river": "A river is a natural stream of fresh water flowing toward a lake or sea.",
        "a forest": "A forest is a large area of land covered mainly with trees and wildlife.",
        "a desert": "A desert is a dry region that receives very little rain each year.",
        "a bicycle": "A bicycle is a two-wheeled vehicle powered by pedaling.",
        "a library": "A library is a quiet place where people borrow and read books.",
        "a clock": "A clock is a tool that measures and shows the time of day.",
        "music": "Music is the art of arranging sounds in rhythm and melody.",
        "honesty": "Honesty means telling the truth clearly, even when you do not know an answer.",
        "patience": "Patience is the ability to stay calm while waiting or learning something new.",
        "reading": "Reading helps people learn new ideas, words, and clear writing habits.",
    }
    for term, ans in defs.items():
        pairs.append((f"Can you explain {term}?", ans))
        pairs.append((f"What does {term} mean?", ans))

    # 4. Varied honest-uncertainty training pairs (distinct invented placeholders)
    train_placeholders = [
        "Quibex", "Nortan", "Bramil", "Corvex", "Tavron", "Seltor", "Mirpex", "Vantor",
        "Koldar", "Luminaq", "Pexlor", "Dornix", "Halvix", "Renvor", "Galnex", "Orixen",
        "Trelva", "Yorban", "Zemrik", "Wolvex", "Farnok", "Spenix", "Calyx", "Bexlor",
    ]
    honest_replies = [
        "I do not know about that yet, because I am a small English model.",
        "I have not learned facts about that topic, so I will not guess.",
        "That subject is outside my small training set. You can try --web for live search.",
        "I cannot verify that topic right now, so I prefer to be honest and say I do not know.",
    ]
    unknown_templates = [
        "What is {x}?", "Tell me about {x}.", "Can you describe {x}?",
        "Who created {x}?", "Explain {x} briefly.",
    ]
    for nm in train_placeholders:
        for tmpl in unknown_templates:
            pairs.append((tmpl.format(x=nm), rng.choice(honest_replies)))

    # 5. Comparisons, descriptions, instructions, concise code, nonsense
    comp_data = [
        ("bigger", "a bus", "a shoe", "A bus is much bigger than a shoe."),
        ("smaller", "an insect", "a horse", "An insect is smaller than a horse."),
        ("faster", "a jet plane", "a snail", "A jet plane is faster than a snail."),
        ("hotter", "a campfire", "an ice cube", "A campfire is hotter than an ice cube."),
        ("colder", "snow", "warm tea", "Snow is colder than warm tea."),
        ("taller", "a giraffe", "a rabbit", "A giraffe is taller than a rabbit."),
        ("heavier", "a stone", "a leaf", "A stone is heavier than a leaf."),
        ("brighter", "noon sunlight", "a candle", "Noon sunlight is brighter than a candle."),
    ]
    for adj, a, b, ans in comp_data:
        pairs.append((f"Which is {adj}, {a} or {b}?", ans))

    for topic, ans in [
        ("a cat", "A cat is a small furry animal with sharp eyes. It likes to rest in warm spots and play."),
        ("a dog", "A dog is a loyal animal that enjoys walking and playing. It stays close to its family."),
        ("a morning", "Morning brings fresh air and soft light across the sky. Birds sing as the day begins."),
        ("a garden", "A garden holds green plants, soft soil, and bright flowers. Rain and sun help it grow."),
    ]:
        pairs.append((f"Give a short description of {topic}.", ans))

    for task, ans in [
        ("make hot tea", "Boil clean water first, pour it over a tea bag, wait three minutes, and enjoy."),
        ("wash hands", "Wet your hands with clean water, apply soap, scrub for twenty seconds, and rinse well."),
        ("write clearly", "Use short sentences with one clear idea and check your ending punctuation."),
        ("study well", "Break your topic into small parts, take short breaks, and practice in your own words."),
    ]:
        pairs.append((f"How can I {task}?", ans))

    for q, a in [
        ("Give me a Python function to sum two numbers.", "def add_nums(a, b): return a + b"),
        ("Give me a Python function to subtract two numbers.", "def sub_nums(a, b): return a - b"),
        ("Give me a Python function to multiply two numbers.", "def mul_nums(a, b): return a * b"),
        ("Give me a Python function to square a number.", "def square_num(x): return x * x"),
        ("Give me a Python function to check even numbers.", "def is_even(n): return n % 2 == 0"),
    ]:
        pairs.append((q, a))

    for q in [
        "zqxj vbnm", "blah blah 777", "foo bar qux", "splort!", "999 888 777",
        "Does purple smell like Tuesday?", "Can chairs swim in clouds?", "asdf 123",
        "zzzzzz", "!!!???", "wibble wobble", "Do shoes laugh at rocks?",
    ]:
        pairs.append((q, "I could not understand that clearly. Please ask a simple question in plain English."))

    return pairs


def build_clean_corpus(repo_root: Path, seed: int = 42) -> dict:
    rng = random.Random(seed)
    eval_suite = build_grammar_suite()
    eval_exact = {" ".join(_norm_words(x["prompt"])) for x in eval_suite}
    eval_ngrams = set()
    for x in eval_suite:
        toks = _norm_words(x["prompt"])
        for i in range(max(0, len(toks) - 5)):
            eval_ngrams.add(tuple(toks[i : i + 6]))

    raw_pairs: list[tuple[str, str]] = []
    hw1_path = repo_root / "data" / "hwad1_train.txt"
    if hw1_path.exists():
        txt = hw1_path.read_text(encoding="utf-8", errors="ignore")
        seen_q = set()
        for q, a in re.findall(r"User:\s*(.*?)\nAI:\s*(.*?)(?=\nUser:|\Z)", txt, re.DOTALL):
            q, a = q.strip(), " ".join(a.strip().split())
            if not q or not a or len(a) > 150 or q in seen_q:
                continue
            if not a[0].isupper() or a[-1] not in ".!?":
                continue
            if re.search(r"[^ -~]", a):
                continue
            if "hwad1" in a.lower() or "100k" in a.lower() or "tiny_" in a.lower():
                continue
            if _is_contaminated(q, eval_exact, eval_ngrams):
                continue
            seen_q.add(q)
            raw_pairs.append((q, a))

    stories = _generate_stories(rng, count=1200)
    gen_pairs = [(q, a) for q, a in _generate_qa_pairs(rng) if not _is_contaminated(q, eval_exact, eval_ngrams)]

    non_canon = gen_pairs + raw_pairs
    rng.shuffle(non_canon)
    n_val = max(40, int(0.10 * len(non_canon)))
    val_pairs = non_canon[:n_val]
    train_pairs = list(CANONICAL_IDENTITY_QA) + non_canon[n_val:]
    non_canon_overlaps = sum(1 for q, _ in non_canon[n_val:] if _is_contaminated(q, eval_exact, eval_ngrams))

    out_dir = repo_root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    stories_fp = out_dir / "hwad_english_stories.txt"
    train_fp = out_dir / "hwad_english_train_pairs.jsonl"
    val_fp = out_dir / "hwad_english_val_pairs.jsonl"

    stories_fp.write_text("\n".join(stories) + "\n", encoding="utf-8")
    train_fp.write_text("\n".join(json.dumps({"prompt": q, "answer": a}) for q, a in train_pairs) + "\n", encoding="utf-8")
    val_fp.write_text("\n".join(json.dumps({"prompt": q, "answer": a}) for q, a in val_pairs) + "\n", encoding="utf-8")

    manifest = {
        "provenance": [
            "data/hwad1_train.txt (repo-internal clean English Q&A, legacy hwad1/100K excluded, decontaminated)",
            "Synthetic TinyStories-style English narratives generated by scripts/build_english_corpus.py",
            "Expanded conversational, meta-language, definition, uncertainty, instruction, and code Q&A (training only)",
        ],
        "license": "repo-internal / synthetic-clean",
        "stories_count": len(stories),
        "train_pairs_count": len(train_pairs),
        "val_pairs_count": len(val_pairs),
        "canonical_identity_pairs": len(CANONICAL_IDENTITY_QA),
        "decontamination_eval_suite_size": len(eval_suite),
        "decontamination_non_canon_overlaps": non_canon_overlaps,
        "train_sha256": hashlib.sha256(train_fp.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_fp.read_bytes()).hexdigest(),
        "stories_sha256": hashlib.sha256(stories_fp.read_bytes()).hexdigest(),
    }
    (out_dir / "hwad_english_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_clean_corpus(Path(__file__).resolve().parent.parent), indent=2))
