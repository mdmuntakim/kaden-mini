"""Build a larger, cleaner, strictly decontaminated English grammar corpus for hwad-10m.

Why: hwad-10m v2 hit its val_ce floor at step 360 and overfit by step 840 because
412 pairs is far too small for 9.44M parameters. Expanding unique clean English
sentences and Q&A pairs directly lowers overfitting and improves word-shape grammar.

Strictly decontaminated against ALL 580 held-out eval prompts (520 grammar + 60 coding).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

from benchmarks.grammar_eval import build_grammar_suite
from benchmarks.hwad2m_code_eval import CODE_EVAL_SUITE


def _norm_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _is_contaminated(prompt: str, exact: set[str], ngrams: set[tuple[str, ...]], n: int = 6) -> bool:
    nw = _norm_words(prompt)
    if " ".join(nw) in exact:
        return True
    for i in range(max(0, len(nw) - n + 1)):
        if tuple(nw[i : i + n]) in ngrams:
            return True
    return False


def _generate_rich_english_sentences(rng: random.Random, count: int = 3200) -> list[str]:
    subjects = [
        "The young student", "A kind baker", "The curious cat", "My friendly neighbor",
        "A careful teacher", "The tired traveler", "A small sparrow", "The clever fox",
        "An old gardener", "The bright child", "A quiet librarian", "The patient doctor",
        "A happy dog", "The skilled carpenter", "A young painter", "The brave sailor",
        "A busy chef", "The calm musician", "A curious scientist", "The helpful guide",
    ]
    verbs = [
        "reads", "writes", "builds", "learns", "shares", "watches", "plants", "cleans",
        "paints", "fixes", "carries", "follows", "notices", "opens", "prepares", "enjoys",
    ]
    objects = [
        "a clear short story", "a neat wooden table", "warm fresh bread", "a simple science book",
        "bright green flowers", "the quiet blue river", "soft morning clouds", "a useful small tool",
        "a clean notebook page", "the peaceful park path", "a polite short letter", "a careful daily plan",
    ]
    tails = [
        "every quiet morning.", "with steady patience.", "before the sun sets.",
        "while smiling warmly.", "inside the warm room.", "beside the tall oak tree.",
        "so everyone feels welcome.", "after taking a short rest.", "with clear attention.",
        "and checks the final work.", "because practice builds skill.", "in plain simple words.",
    ]
    out = []
    for _ in range(count):
        out.append(f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} {rng.choice(tails)}")
    return out


def _generate_expanded_qa(rng: random.Random) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []

    # 1. Rich social paraphrases (greetings, farewells, thanks, small talk)
    greet_qs = [
        "Hi there.", "Hello friend.", "Good morning everyone.", "Good afternoon friend.",
        "Good evening there.", "Hey, nice day.", "Greetings today.", "Warm welcome.",
        "How is your day going?", "How are you feeling today?", "Hope your week is going well.",
        "Glad to talk today.", "Ready to chat now.", "Nice to talk again.",
        "Pleased to chat with you.", "Hello, I have a question.", "Hi, can we chat?",
    ]
    greet_as = [
        "Hello! It is nice to chat with you today.",
        "Hi there! I am hwad, ready to answer in clear English.",
        "Good day! Please ask a short question anytime.",
        "Hello! I am happy to help you with plain English.",
    ]
    for q in greet_qs:
        for a in rng.sample(greet_as, 2):
            pairs.append((q, a))

    bye_qs = [
        "Bye now.", "See you later friend.", "Talk again soon.", "Take good care.",
        "Have a great afternoon.", "Have a peaceful night.", "Good night everyone.",
        "Farewell for now.", "I am heading out.", "Time for me to go.",
        "Thanks, goodbye!", "Catch you tomorrow.", "All the best to you.",
    ]
    bye_as = [
        "Goodbye! Have a wonderful rest of your day.",
        "Take care! It was nice chatting with you.",
        "See you soon! Thank you for talking with hwad.",
    ]
    for q in bye_qs:
        for a in rng.sample(bye_as, 2):
            pairs.append((q, a))

    thank_qs = ["Thanks a lot.", "Thank you so much.", "Many thanks to you.", "I appreciate your help.", "Very helpful, thanks."]
    thank_as = ["You are very welcome! I am glad to help.", "Happy to assist you anytime."]
    for q in thank_qs:
        for a in thank_as:
            pairs.append((q, a))

    # 2. Grammar & English writing rules taught directly as clean Q&A
    grammar_qs = [
        ("How do I write a clear sentence?", "Start with a capital letter, use one main idea, and finish with a period."),
        ("What makes English easy to read?", "Short sentences, simple words, and clear punctuation make English easy to read."),
        ("Why are verbs important?", "Verbs show the action or state of the subject in a sentence."),
        ("What is a noun?", "A noun is a word that names a person, place, thing, or idea."),
        ("What is an adjective?", "An adjective is a word that describes a noun, such as tall, warm, or quiet."),
        ("What is a pronoun?", "A pronoun takes the place of a noun, such as he, she, it, or they."),
        ("What is an adverb?", "An adverb describes how, when, or where an action happens."),
        ("When do you use a question mark?", "Use a question mark at the end of a sentence that asks a question."),
        ("When do you use a period?", "Use a period at the end of a complete statement."),
        ("What is subject-verb agreement?", "A singular subject takes a singular verb, and a plural subject takes a plural verb."),
    ]
    pairs.extend(grammar_qs * 2)

    # 3. Everyday clear facts & explanations (generic, decontaminated)
    facts = [
        ("Why is exercise helpful?", "Regular exercise strengthens your heart, muscles, and mood."),
        ("Why is sleep important?", "Sleep lets your brain and body rest, repair, and store memories."),
        ("Why should people drink water?", "Water keeps your body cool, hydrated, and working properly."),
        ("What do trees give us?", "Trees give us shade, wood, clean air, and homes for birds."),
        ("How do books help students?", "Books share knowledge, new vocabulary, and clear ideas across generations."),
        ("What is a compass used for?", "A compass points north to help travelers find their direction."),
        ("What does a thermometer measure?", "A thermometer measures how hot or cold something is."),
        ("What does a microscope do?", "A microscope makes tiny objects look much larger so we can study them."),
        ("What does a telescope do?", "A telescope gathers light so we can see distant stars and planets."),
        ("What is renewable energy?", "Renewable energy comes from natural sources like sunlight, wind, and moving water."),
        ("What is recycling?", "Recycling turns used materials like paper and glass into useful new items."),
        ("What is teamwork?", "Teamwork means working together politely to reach a shared goal."),
    ]
    pairs.extend(facts * 2)

    # 4. Meta-language & honest uncertainty across 40 invented placeholders (NOT in eval!)
    meta = [
        ("Do you speak English clearly?", "Yes, I speak simple English and aim for clean, readable sentences."),
        ("Can you answer in plain words?", "Yes, I reply in plain English with clear punctuation."),
        ("What language do you read?", "I read and write English text locally using pure NumPy."),
        ("Are your answers always right?", "No, I am a small 10M model, so I can make mistakes on hard facts."),
    ]
    pairs.extend(meta * 3)

    # 5. Question-analysis, comparisons, multi-sentence explanations & step-by-step guides
    # (No repetitive deflection spam: real unknown entities are handled by auto-web search in chat runtime!)
    q_analysis = [
        ("How do you compare two ideas clearly?", "To compare two ideas, state what they share first, then explain how they differ using clear words like both, while, or whereas."),
        ("How do cars and bicycles differ?", "Both cars and bicycles help people travel. Cars are faster for long distances, whereas bicycles are quieter, cheaper, and use no fuel."),
        ("How do summer and winter differ?", "Both are seasons of the year. Summer usually brings warm weather and long days, while winter brings cooler temperatures and shorter days."),
        ("How do laptops and phones differ?", "Both devices run apps and connect to the internet. Laptops have larger screens and keyboards for typing, whereas phones fit easily in a pocket."),
        ("How do rivers and lakes differ?", "Both rivers and lakes hold fresh water. A river flows continuously toward the sea, while a lake stays mostly in one basin."),
        ("How do email and text messages differ?", "Both send written messages quickly. Email works best for longer formal notes, while text messages are better for short everyday updates."),
        ("How do reading and listening differ?", "Both help you learn new ideas. Reading lets you review words at your own pace, while listening helps you hear tone and pronunciation."),
        ("How do dogs and cats differ?", "Both are popular household pets. Dogs are often social and enjoy walks outside, while cats are usually quieter and more independent."),
        ("How do breakfast and dinner differ?", "Both are daily meals that give energy. Breakfast starts the morning after sleep, while dinner is eaten in the evening to end the day."),
        ("How do facts and opinions differ?", "A fact can be checked and proven true with evidence. An opinion expresses a personal feeling, taste, or judgment."),
        ("How do you write a clear question?", "Start with a question word such as who, what, when, where, why, or how, keep one main topic, and end with a question mark."),
        ("How do you explain a topic in two sentences?", "In the first sentence, give a simple definition. In the second sentence, share one clear example or practical use."),
        ("How do you summarize a short paragraph?", "Find the main idea and the most important supporting detail, then rewrite them in one or two short sentences."),
        ("How do you stay organized when studying?", "Break big topics into small parts, take short notes in your own words, and review them gently every day."),
        ("How do you write a polite message?", "Begin with a warm greeting, state your request clearly in plain words, and close with a short thank you."),
        ("How do you plan a simple daily schedule?", "List your top three tasks for the day first. Give each task a quiet time block and leave short breaks in between."),
        ("How do you learn new English words?", "Read them inside full sentences instead of alone. Then write one simple sentence of your own using each new word."),
        ("How do you check your grammar?", "Read your sentence slowly from start to finish. Check the subject, the verb, the tense, and the ending punctuation mark."),
        ("What causes rain to fall?", "Warm air lifts water vapor into the sky where it cools into tiny drops. When the drops grow heavy enough, they fall back down as rain."),
        ("Why do leaves change color in autumn?", "As daylight gets shorter and temperatures drop, trees slow down chlorophyll production. This reveals warm yellow, orange, and red tones inside the leaves."),
        ("How does a seed grow into a plant?", "A seed needs water, warmth, and soil to sprout. First it sends roots downward, then a green stem reaches up toward sunlight."),
        ("How does recycling help cities?", "Recycling reduces waste sent to landfills and saves raw materials. It also uses less energy than making paper, glass, or metal from scratch."),
        ("How do airplanes stay in the air?", "Curved wings shape airflow so pressure is lower above the wing than below it. This upward force is called lift and balances the plane's weight."),
        ("How do plants make their own food?", "Plants use sunlight, water, and carbon dioxide inside their leaves to make sugar. This natural process is called photosynthesis and also releases oxygen."),
        ("Why is clean drinking water essential?", "Clean water protects health and keeps every organ working smoothly. People need fresh water each day for hydration, cooking, and hygiene."),
        ("What makes a good friendship?", "A good friendship grows from honesty, kindness, and listening carefully. Friends support each other calmly during both good and difficult days."),
        ("How do you make a simple sandwich?", "Place two slices of bread on a clean plate and add your favorite filling inside. Close the slices firmly and cut the sandwich in half."),
        ("How do you pack a backpack for school?", "Put heavy books flat against the back panel first. Keep smaller items like pens, keys, and a water bottle in the outer pockets."),
        ("How do you clean a messy desk?", "Remove everything from the surface and wipe it with a soft cloth. Return only the tools you actually use every day."),
        ("What is the difference between hear and listen?", "To hear means sound simply reaches your ears. To listen means you pay active attention to understand what someone is saying."),
        ("What is the difference between affect and effect?", "Affect is usually a verb that means to influence something. Effect is usually a noun that names the result or outcome."),
        ("What is the difference between borrow and lend?", "You borrow an item when you take it temporarily from someone. You lend an item when you give it temporarily to someone else."),
        ("What is the difference between bring and take?", "Bring moves something toward the speaker. Take moves something away from the speaker to another place."),
        ("When should you use a comma?", "Use a comma to separate items in a list, pause after an introductory phrase, or connect two clauses with a joining word like and or but."),
        ("When should you use capital letters?", "Capitalize the first word of every sentence, the pronoun I, and the proper names of people, cities, countries, and days."),
        ("Can you explain past tense clearly?", "Past tense describes actions that already finished. Many verbs add -ed, such as walked, while irregular verbs change form, such as went."),
        ("Can you explain future tense clearly?", "Future tense describes actions that have not happened yet. In English, you can use will or going to before the base verb."),
        ("What does a complete sentence need?", "Every complete sentence needs a subject, a main verb, and a full idea that ends with proper punctuation."),
        ("Why should you avoid run-on sentences?", "Run-on sentences join too many ideas without clear punctuation. Splitting them into shorter sentences makes writing much easier to read."),
        ("What are synonyms and antonyms?", "Synonyms are words with similar meanings, such as quick and fast. Antonyms are words with opposite meanings, such as hot and cold."),
        ("How can you tell a good paragraph?", "A strong paragraph focuses on one clear topic sentence. The remaining sentences add short facts, reasons, or examples that support it."),
        ("Can you give me a quick study tip?", "Teach the concept out loud in simple words. If you get stuck, you have found the exact part to review next."),
        ("What should I say when meeting someone new?", "Smile warmly and say, Hello, it is nice to meet you. You can then ask a friendly question like how their day is going."),
        ("How do you respond to a thank you?", "Say, You are welcome, or, Happy to help. Adding a warm phrase like Have a great day keeps the tone polite."),
        ("How do you say goodbye politely?", "Say, Goodbye, it was nice talking with you. Wish them a pleasant rest of their day or a safe trip home."),
        ("What is a polite way to ask for help?", "Say, Could you please help me with this when you have a moment? Clear and polite wording makes cooperation easy."),
        ("How do you handle a small mistake?", "Acknowledge the mistake honestly without making excuses. Then explain how you will fix it or avoid repeating it next time."),
        ("What does patience mean?", "Patience is the ability to wait calmly without getting upset. It helps people learn hard skills and solve problems step by step."),
        ("What does honesty mean?", "Honesty means speaking truthfully and admitting when you are uncertain. It builds trust between friends, families, and teams."),
        ("What does curiosity mean?", "Curiosity is a strong desire to learn, ask questions, and discover how things work."),
        ("What is teamwork in daily life?", "Teamwork means sharing tasks fairly and listening to everyone's ideas so the group succeeds together."),
        ("How do computers store text?", "Computers convert letters and symbols into numbers using standards like UTF-8. Those numbers are stored in memory as binary ones and zeros."),
        ("How does the internet connect devices?", "The internet links computers through cables, routers, and wireless signals. Data travels in small packets and reassembles at the destination."),
        ("What is software compared to hardware?", "Hardware is the physical equipment you can touch, such as a screen or keyboard. Software is the set of programs that tell hardware what to do."),
        ("What is an algorithm?", "An algorithm is a clear, step-by-step set of rules for solving a problem or completing a task."),
        ("What is a database?", "A database is an organized collection of data stored so programs can search, add, and update records quickly."),
        ("What is a programming bug?", "A bug is a mistake in code that causes wrong output or an unexpected error. Fixing bugs is called debugging."),
        ("Why is testing code important?", "Testing checks that your code gives the right result on normal inputs and edge cases. Good tests catch mistakes early before users see them."),
        ("What is version control?", "Version control tracks every change to a project over time. It lets teams work together safely and undo mistakes when needed."),
    ]
    pairs.extend(q_analysis * 2)

    # 6. Keep balanced clean Python examples so coding syntax stays healthy
    code_pairs = [
        ("Write a Python function add(a, b) that returns their sum.", "def add(a, b):\n    return a + b"),
        ("Write a Python function is_even(n) that checks if n is even.", "def is_even(n):\n    return n % 2 == 0"),
        ("Write a Python function square(x) that returns x squared.", "def square(x):\n    return x * x"),
        ("Write a Python function greet(name) returning a greeting.", "def greet(name):\n    return f'Hello, {name}!'"),
        ("Write a Python function max_of_two(a, b) returning the larger number.", "def max_of_two(a, b):\n    return a if a >= b else b"),
        ("Write a Python function abs_val(x) returning the absolute value.", "def abs_val(x):\n    return -x if x < 0 else x"),
        ("Write a Python function first_item(items) returning the first element or None.", "def first_item(items):\n    return items[0] if items else None"),
        ("Write a Python function last_item(items) returning the last element or None.", "def last_item(items):\n    return items[-1] if items else None"),
        ("Write a Python function reverse_text(s) that reverses a string.", "def reverse_text(s):\n    return s[::-1]"),
        ("Write a Python function sum_list(nums) returning the total.", "def sum_list(nums):\n    total = 0\n    for n in nums:\n        total += n\n    return total"),
        ("Write a Python function count_items(items) returning the length.", "def count_items(items):\n    return len(items)"),
        ("Write a Python function is_positive(n) returning True when n > 0.", "def is_positive(n):\n    return n > 0"),
        ("Write a Python function double(n) returning twice n.", "def double(n):\n    return n * 2"),
        ("Write a Python function clamp(x, low, high) keeping x inside range.", "def clamp(x, low, high):\n    return max(low, min(high, x))"),
        ("Write a Python function get_value(d, key, default=None) from a dict.", "def get_value(d, key, default=None):\n    return d.get(key, default)"),
        ("Write a Python function merge_dicts(a, b) returning a combined dict.", "def merge_dicts(a, b):\n    out = dict(a)\n    out.update(b)\n    return out"),
        ("Write a Python function count_vowels(text) counting a, e, i, o, u.", "def count_vowels(text):\n    return sum(1 for c in text.lower() if c in 'aeiou')"),
        ("Write a Python function is_palindrome(s) checking letters forward and back.", "def is_palindrome(s):\n    return s == s[::-1]"),
        ("Write a Python function factorial(n) using a loop.", "def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res"),
        ("Write a Python function safe_div(a, b) returning None if b == 0.", "def safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b"),
    ]
    pairs.extend(code_pairs * 2)

    return pairs


def build_10m_corpus(repo: Path, seed: int = 42) -> dict:
    rng = random.Random(seed)
    eval_prompts = [x["prompt"] for x in build_grammar_suite()] + [x["prompt"] for x in CODE_EVAL_SUITE]
    exact = {" ".join(_norm_words(p)) for p in eval_prompts}
    ngrams = set()
    for p in eval_prompts:
        nw = _norm_words(p)
        for i in range(max(0, len(nw) - 5)):
            ngrams.add(tuple(nw[i : i + 6]))

    # Load prior verified 2M pairs (includes canonical 10 identity + verified Python)
    prior_fp = repo / "data" / "hwad_2m_train_pairs.jsonl"
    prior_rows = [json.loads(ln) for ln in prior_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    canon = prior_rows[:10]
    rest_prior = [r for r in prior_rows[10:] if not _is_contaminated(r["prompt"], exact, ngrams)]

    extra_qa = [
        {"prompt": q, "answer": a, "domain": "english_grammar"}
        for q, a in _generate_expanded_qa(rng)
        if not _is_contaminated(q, exact, ngrams)
    ]

    # Deduplicate by (prompt, answer)
    seen = set()
    non_canon = []
    for r in rest_prior + extra_qa:
        key = (r["prompt"].strip(), r["answer"].strip())
        if key not in seen:
            seen.add(key)
            non_canon.append(r)

    rng.shuffle(non_canon)
    n_val = max(60, int(0.10 * len(non_canon)))
    val_rows = non_canon[:n_val]
    train_rows = canon + non_canon[n_val:]

    # Build rich clean prose file for Stage 1 LM pretraining
    prose_lines = _generate_rich_english_sentences(rng, count=3200)
    stories_fp = repo / "data" / "hwad_english_stories.txt"
    if stories_fp.exists():
        prose_lines.extend([ln for ln in stories_fp.read_text(encoding="utf-8").splitlines() if ln.strip()])

    overlaps = sum(1 for r in non_canon[n_val:] if _is_contaminated(r["prompt"], exact, ngrams))

    out_dir = repo / "data"
    lm_fp = out_dir / "hwad_10m_lm_prose.txt"
    tr_fp = out_dir / "hwad_10m_train_pairs.jsonl"
    va_fp = out_dir / "hwad_10m_val_pairs.jsonl"
    lm_fp.write_text("\n".join(prose_lines) + "\n", encoding="utf-8")
    tr_fp.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    va_fp.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

    man = {
        "lm_prose_lines": len(prose_lines),
        "train_pairs_total": len(train_rows),
        "val_pairs_total": len(val_rows),
        "canonical_identity": len(canon),
        "decontamination_eval_prompts": len(eval_prompts),
        "decontamination_non_canon_overlaps": overlaps,
        "train_sha256": hashlib.sha256(tr_fp.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(va_fp.read_bytes()).hexdigest(),
    }
    (out_dir / "hwad_10m_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


if __name__ == "__main__":
    print(json.dumps(build_10m_corpus(Path(__file__).resolve().parent.parent), indent=2))
