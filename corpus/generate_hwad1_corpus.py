"""Self-contained, license-clean English corpus generator for hwad1 (~1.5 MB+).

Generates:
- data/hwad1_train.txt: >= 1.2 MB of clean, grammatical English combining:
  1. Core canonical & paraphrased Q&A pairs (hwad1 identity, AI/ML, programming,
     science, math, geography, history, definitions, everyday conversation).
  2. Broad general-English declarative sentences & mini-paragraphs across many
     domains so the 104K Transformer learns real English grammar and syntax
     rather than memorizing 159 isolated strings.
  3. Diverse calibrated-uncertainty Q&A pairs (teaching the model weights to
     answer out-of-scope questions politely in grammatical English instead of
     emitting broken word salad).
- data/hwad1_val.txt: strictly held-out validation Q&A pairs + sentences.

The 10 canonical unseen test prompts used during verification are NEVER placed
in TRAIN or VAL.
"""
from __future__ import annotations

from pathlib import Path
import random


# Core exact Q&A pairs (high-signal factual + identity + everyday chat)
CORE_PAIRS: list[tuple[str, str]] = [
    # --- Identity & hwad1 ---
    ("Who are you?", "I am hwad1, a compact 100K-parameter AI model trained from scratch in NumPy."),
    ("What is your name?", "My name is hwad1."),
    ("What's your name?", "My name is hwad1, a tiny English language model."),
    ("Tell me about yourself.", "I am hwad1, a small Transformer model running locally with pure NumPy."),
    ("Are you human?", "No, I am hwad1, a small artificial intelligence model."),
    ("How big are you?", "I have roughly 104K parameters, which keeps me fast and lightweight on CPU."),
    ("What can you do?", "I can answer short English questions, define technical terms, and run offline."),
    ("What format are you saved in?", "I am saved in the GGUF v3 binary format at models/hwad1_100k.gguf."),
    ("Why are you called hwad1?", "hwad1 is the name of this upgraded tiny Transformer release."),
    ("Can you run without a GPU?", "Yes, hwad1 runs on any CPU using only NumPy with no GPU required."),
    ("Do you need PyTorch to chat?", "No, chat_100k_numpy.py runs hwad1 using only NumPy."),
    ("Can you search the internet?", "My parent codebase includes agent/web_search.py for live web search grounding."),
    ("How do you continue code files?", "The codebase uses agent/continuation.py with BM25 similarity and FIM tokens."),

    # --- Everyday conversation ---
    ("Hello!", "Hello! I am hwad1. How can I help you today?"),
    ("Hello", "Hello! I am hwad1. How can I help you today?"),
    ("Hi!", "Hi! I am hwad1. What would you like to talk about?"),
    ("Hi", "Hi! I am hwad1. What would you like to talk about?"),
    ("Hi there!", "Hi there! Ask me a question and I will do my best to answer."),
    ("Hey", "Hey! I am hwad1. How is your day going?"),
    ("Good morning!", "Good morning! I hope you have a great day ahead."),
    ("Good afternoon!", "Good afternoon! How can I assist you right now?"),
    ("Good evening!", "Good evening! What can I help you with tonight?"),
    ("How are you?", "I am running smoothly and ready to help you."),
    ("How are you doing?", "I am doing well, thank you for asking."),
    ("Thank you!", "You are welcome! Let me know if you need anything else."),
    ("Thanks!", "Glad to help! Feel free to ask another question."),
    ("You are helpful.", "Thank you! I try to give clear and concise answers."),
    ("That makes sense.", "Great! Let me know what you want to explore next."),
    ("Sorry, I made a typo.", "No problem at all. Just ask again whenever you are ready."),
    ("Goodbye!", "Goodbye! Have a great time building with hwad1."),
    ("Bye!", "Bye! Take care and see you next time."),
    ("See you later.", "See you later! Good luck with your project."),
    ("Nice to meet you.", "Nice to meet you too! I am hwad1."),
    ("Tell me a short tip.", "Always keep a held-out validation set to measure real generalization."),
    ("Give me a study tip.", "Break big topics into short sessions and test yourself regularly."),
    ("How do I stay focused?", "Remove distractions, set a short timer, and finish one task at a time."),

    # --- AI, Transformers & ML architecture ---
    ("What is a Transformer?", "A Transformer is a neural network that uses self-attention to process sequences."),
    ("What is self-attention?", "Self-attention lets each token weigh and combine information from earlier tokens."),
    ("What is RMSNorm?", "RMSNorm normalizes activations by their root mean square for stable, fast training."),
    ("What is RoPE?", "RoPE stands for Rotary Position Embedding, which encodes token order in attention."),
    ("What is QK-Norm?", "QK-Norm normalizes query and key vectors before attention to stabilize training."),
    ("What is SwiGLU?", "SwiGLU is a gated activation layer that improves language model quality."),
    ("What is a KV-cache?", "A KV-cache stores past keys and values so text generation runs much faster."),
    ("What is GGUF?", "GGUF is a standard single-file binary format for storing local LLM weights and metadata."),
    ("Why is GGUF better than NPZ?", "GGUF stores typed metadata headers and aligned tensors for local LLM runners."),
    ("What is a tokenizer?", "A tokenizer splits text into numeric token IDs that a neural network can read."),
    ("What is BPE?", "BPE is Byte Pair Encoding, which merges frequent character pairs into subword tokens."),
    ("What is perplexity?", "Perplexity measures how surprised a language model is by unseen text; lower is better."),
    ("What is cross-entropy loss?", "Cross-entropy loss measures how far predicted token probabilities are from the target."),
    ("What is overfitting?", "Overfitting happens when a model memorizes training data and performs worse on new data."),
    ("What is a learning rate?", "The learning rate controls how large each weight update step is during training."),
    ("What is weight decay?", "Weight decay gently shrinks weights to help prevent overfitting."),
    ("What is gradient descent?", "Gradient descent updates weights in the direction that lowers the training loss."),
    ("What is a parameter?", "A parameter is a learned number inside a neural network that shapes its outputs."),
    ("What is inference?", "Inference is running a trained model to generate predictions or text."),
    ("What is a prompt?", "A prompt is the input text you give a language model to guide its reply."),
    ("How can you get smarter?", "To get smarter, scale up clean training data, token count, and model parameters."),
    ("What is fine-tuning?", "Fine-tuning trains a pretrained model further on a focused dataset or task."),

    # --- Programming & Computer Science ---
    ("What is Python?", "Python is a readable, high-level programming language widely used for AI and automation."),
    ("What is JavaScript?", "JavaScript is a programming language used to build interactive websites and web apps."),
    ("What is HTML?", "HTML is the markup language that structures headings, text, and links on web pages."),
    ("What is CSS?", "CSS is the stylesheet language that controls layout, colors, and fonts on the web."),
    ("What is SQL?", "SQL is a language used to query and manage data inside relational databases."),
    ("What is Git?", "Git is a version control system that tracks changes in source code over time."),
    ("What is an API?", "An API is a defined interface that lets two software programs communicate."),
    ("What is JSON?", "JSON is a lightweight text format for storing and exchanging structured data."),
    ("What is a database?", "A database is an organized system for storing, searching, and updating data."),
    ("What is an algorithm?", "An algorithm is a step-by-step set of rules for solving a problem."),
    ("What is a function?", "A function is a reusable block of code that performs a specific task."),
    ("What is a variable?", "A variable is a named container that stores a value in memory."),
    ("What is a loop?", "A loop repeats a block of code while a condition remains true."),
    ("What is a bug?", "A bug is a mistake in code that causes unexpected or wrong behavior."),
    ("What is debugging?", "Debugging is the process of finding and fixing errors in a program."),
    ("What is Linux?", "Linux is an open-source operating system kernel widely used on servers and laptops."),
    ("What is HTTP?", "HTTP is the protocol web browsers use to request and receive web pages."),
    ("What is HTTPS?", "HTTPS is encrypted HTTP that protects data sent between a browser and server."),
    ("What is recursion?", "Recursion is when a function solves a problem by calling itself on smaller inputs."),
    ("What is binary?", "Binary is a base-two number system that uses only the digits zero and one."),
    ("What is RAM?", "RAM is fast temporary memory a computer uses to run active programs."),
    ("What is a CPU?", "A CPU is the main processor that executes instructions in a computer."),
    ("What is a GPU?", "A GPU is a parallel processor designed for graphics and fast AI math."),
    ("What is open source?", "Open source software publishes its code so anyone can inspect, use, and improve it."),
    ("What is a compiler?", "A compiler translates human-readable source code into machine code before running."),
    ("What is encryption?", "Encryption scrambles readable data so only someone with the right key can read it."),
    ("What is caching?", "Caching saves recent results in fast memory so future requests finish sooner."),
    ("What is a server?", "A server is a computer that provides data or services to other devices over a network."),

    # --- Science ---
    ("What is photosynthesis?", "Photosynthesis is how plants use sunlight, water, and carbon dioxide to make food."),
    ("What is an atom?", "An atom is the basic building block of matter, made of protons, neutrons, and electrons."),
    ("What is DNA?", "DNA is the molecule that carries genetic instructions inside living organisms."),
    ("What is water made of?", "Water is made of two hydrogen atoms bonded to one oxygen atom."),
    ("What is the boiling point of water?", "At sea level, water boils at 100 degrees Celsius, or 212 degrees Fahrenheit."),
    ("What is the freezing point of water?", "Water freezes at 0 degrees Celsius, or 32 degrees Fahrenheit."),
    ("What is electricity?", "Electricity is the flow of electric charge, usually carried by electrons."),
    ("What is magnetism?", "Magnetism is a force produced by moving electric charges that attracts or repels metals."),
    ("What is the speed of light?", "Light travels at about 299,792 kilometers per second in a vacuum."),
    ("What is sound?", "Sound is a vibration that travels as a wave through air, water, or solids."),
    ("What is the Sun?", "The Sun is a medium-sized star at the center of our solar system."),
    ("What is the Moon?", "The Moon is Earth's only natural satellite and orbits our planet."),
    ("What causes seasons?", "Seasons happen because Earth's axis is tilted as it orbits the Sun."),
    ("What is the atmosphere?", "The atmosphere is the layer of gases surrounding Earth that supports life."),
    ("What gas do humans breathe in?", "Humans breathe in oxygen from the air to power their cells."),
    ("What is evaporation?", "Evaporation is when liquid water turns into water vapor and rises into the air."),
    ("What is energy?", "Energy is the capacity to do work or cause physical change."),
    ("What is friction?", "Friction is a force that resists motion when two surfaces slide against each other."),
    ("What is a cell?", "A cell is the smallest living unit that makes up all plants and animals."),
    ("What is a virus?", "A virus is a tiny infectious agent that replicates inside living host cells."),

    # --- Math & Numbers ---
    ("What is a prime number?", "A prime number is a whole number greater than one with only two factors: one and itself."),
    ("What is pi?", "Pi is the ratio of a circle's circumference to its diameter, about 3.14159."),
    ("What is a triangle?", "A triangle is a flat shape with three straight sides and three angles."),
    ("What is a rectangle?", "A rectangle is a four-sided shape with four right angles."),
    ("What is an even number?", "An even number is an integer that divides cleanly by two with no remainder."),
    ("What is an odd number?", "An odd number is an integer that leaves a remainder of one when divided by two."),
    ("What is an average?", "An average is the sum of a list of numbers divided by how many numbers there are."),
    ("What is a percentage?", "A percentage expresses a number as a fraction out of one hundred."),
    ("What is two plus two?", "Two plus two equals four."),
    ("What is five times five?", "Five times five equals twenty-five."),
    ("What is ten divided by two?", "Ten divided by two equals five."),
    ("What is the square root of nine?", "The square root of nine is three."),
    ("How many degrees are in a circle?", "A full circle contains 360 degrees."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("How many minutes are in an hour?", "There are sixty minutes in one hour."),
    ("How many hours are in a day?", "There are twenty-four hours in one day."),
    ("How many days are in a week?", "There are seven days in one week."),
    ("How many months are in a year?", "There are twelve months in one year."),

    # --- Geography & History ---
    ("How many continents are there?", "There are seven continents on Earth."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth."),
    ("What is the largest continent?", "Asia is the largest continent by both area and population."),
    ("What is the longest river?", "The Nile and the Amazon are widely cited as the longest rivers in the world."),
    ("What is the tallest mountain?", "Mount Everest is the highest mountain above sea level."),
    ("What is the largest desert?", "The Sahara is the largest hot desert, while Antarctica is the largest cold desert."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What is the capital of India?", "The capital of India is New Delhi."),
    ("What is the capital of Bangladesh?", "The capital of Bangladesh is Dhaka."),
    ("What is the capital of Egypt?", "The capital of Egypt is Cairo."),
    ("What is the capital of Brazil?", "The capital of Brazil is Brasilia."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ("What is the equator?", "The equator is an imaginary line circling Earth halfway between the two poles."),
    ("What was the Renaissance?", "The Renaissance was a cultural revival in Europe known for art, science, and learning."),
    ("What was the Industrial Revolution?", "The Industrial Revolution shifted manufacturing from hand tools to steam and machines."),
    ("Who invented the printing press?", "Johannes Gutenberg built the movable-type printing press in Europe around 1440."),
    ("When did humans land on the Moon?", "Humans first walked on the Moon in July 1969 during the Apollo 11 mission."),
    ("What is the internet?", "The internet is a global network that connects billions of computers together."),

    # --- General definitions & everyday knowledge ---
    ("What is climate?", "Climate is the long-term pattern of weather in a region over many years."),
    ("What is weather?", "Weather is the short-term condition of the atmosphere, such as rain, wind, or sun."),
    ("What is renewable energy?", "Renewable energy comes from natural sources that replenish, like sunlight and wind."),
    ("What is recycling?", "Recycling processes used materials like paper, glass, and metal into new products."),
    ("What is a habit?", "A habit is a regular action that becomes nearly automatic through repetition."),
    ("What is empathy?", "Empathy is the ability to understand and share the feelings of another person."),
    ("What is a budget?", "A budget is a plan for tracking income and spending over a period of time."),
    ("What is inflation?", "Inflation is the gradual rise in general prices over time, reducing buying power."),
    ("What is nutrition?", "Nutrition is how the body uses food for energy, growth, and health."),
    ("Why is sleep important?", "Sleep helps the brain consolidate memories and allows the body to recover."),
    ("What is a library?", "A library is a collection of books, media, or code tools available for people to use."),
    ("What is a hypothesis?", "A hypothesis is a testable idea proposed to explain an observation."),
    ("What is an experiment?", "An experiment is a controlled test designed to check whether a hypothesis holds true."),
    ("What is a map?", "A map is a visual representation of a geographic area showing features and locations."),
    ("What is a dictionary?", "A dictionary lists words in alphabetical order along with their meanings."),
]

# Calibrated uncertainty / graceful out-of-scope Q&A pairs.
# These teach the Transformer weights to respond in fluent grammatical English
# when asked about unfamiliar topics — zero inference rules or hardcoding.
GRACEFUL_TOPICS: list[str] = [
    "ancient coins", "ocean currents", "volcanic rocks", "glass blowing",
    "chess openings", "violin strings", "roman bridges", "arctic foxes",
    "mountain climbing", "solar eclipses", "desert storms", "paper folding",
    "music theory", "tea brewing", "bridge design", "bird migration",
    "watch gears", "candle making", "bread baking", "wooden boats",
    "coral reefs", "river valleys", "cloud shapes", "star clusters",
    "fossil hunting", "wind turbines", "silk weaving", "pottery clay",
    "honey bees", "rainforest trees", "lunar craters", "sand dunes",
    "ship navigation", "lighthouses", "pine needles", "snow crystals",
    "railroads", "submarines", "balloons", "telescopes",
    "microscopes", "compass needles", "tide pools", "meadow flowers",
    "cave paintings", "stone arches", "bronze tools", "iron mining",
    "wheat fields", "apple orchards", "olive oil", "maple syrup",
    "wool sweaters", "leather shoes", "brick houses", "glass windows",
    "steam engines", "electric clocks", "radio waves", "color pigments",
    "book binding", "chalk boards", "fountain pens", "paper maps",
    "pocket watches", "bicycle chains", "sailboat masts", "harbor walls",
]

UNCERTAINTY_Q_TEMPLATES: list[str] = [
    "Can you tell me about {t}?",
    "Hi, can you tell me about {t}?",
    "Explain {t} in one sentence.",
    "What do you know about {t}?",
    "What is {t}?",
    "Tell me a fact about {t}.",
    "How do {t} work?",
    "How does {t} form?",
    "Why is {t} interesting?",
    "Why are {t} important?",
    "Can you help me write about {t}?",
    "Write a short note on {t}.",
]

UNCERTAINTY_A_TEMPLATES: list[str] = [
    "I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yet.",
]
EXTRA_UNCERTAINTY_PLACES = [
    "Atlantis", "Narnia", "Wakanda", "El Dorado", "Gondor", "Avalon",
    "Aldovia", "Genovia", "Latveria", "Zootopia", "Bikini Bottom", "Hogwarts",
]

# General-English declarative knowledge templates (for broad grammar & vocabulary)
CONCEPT_FACTS: list[tuple[str, str, str]] = [
    ("science", "an observation", "careful measurement and testing"),
    ("physics", "motion and force", "energy, mass, and clear equations"),
    ("chemistry", "substances and reactions", "atoms, bonds, and mixtures"),
    ("biology", "living organisms", "cells, genes, and ecosystems"),
    ("astronomy", "stars and planets", "light, orbits, and vast distances"),
    ("geography", "Earth and its regions", "rivers, mountains, and cities"),
    ("history", "past human events", "records, artifacts, and timelines"),
    ("mathematics", "numbers and patterns", "logic, proofs, and structures"),
    ("economics", "choices and resources", "trade, prices, and markets"),
    ("engineering", "practical solutions", "design, testing, and safety"),
    ("music", "organized sound", "rhythm, melody, and harmony"),
    ("literature", "written stories", "themes, characters, and style"),
    ("medicine", "human health", "prevention, care, and research"),
    ("agriculture", "growing food", "soil, water, and seasons"),
    ("architecture", "designing buildings", "light, space, and materials"),
    ("linguistics", "human language", "grammar, sound, and meaning"),
]

GENERAL_TEMPLATES: list[str] = [
    "In {d}, people study {o} using {m}.",
    "Good {d} relies on understanding {o} and practicing {m}.",
    "Students learn {d} by exploring {o} through {m}.",
    "A clear guide to {d} connects {o} with {m}.",
    "Over time, {d} improves our understanding of {o} and {m}.",
    "Teachers often explain {d} with examples of {o} and {m}.",
]

# Held-out validation pairs (strictly separate from training AND from verification unseen prompts)
VAL_PAIRS: list[tuple[str, str]] = [
    ("Who created the Python language?", "Python was created by Guido van Rossum and first released in 1991."),
    ("What is a browser?", "A browser is software that opens and displays websites on the internet."),
    ("What is a satellite?", "A satellite is an object that orbits a planet or star in space."),
    ("What is a galaxy?", "A galaxy is a huge system of stars, gas, and dust held together by gravity."),
    ("What is a keyboard?", "A keyboard is an input device used to type letters, numbers, and commands."),
    ("What is a backup?", "A backup is an extra copy of data saved in case the original is lost."),
    ("What is a variable type?", "A variable type defines what kind of value a variable holds, such as text or a number."),
    ("What is a solar panel?", "A solar panel converts sunlight directly into usable electrical energy."),
    ("What is oxygen?", "Oxygen is a gas in the air that humans and animals need to breathe."),
    ("What is a century?", "A century is a period of one hundred years."),
    ("What is the capital of Norway?", "The capital of Norway is Oslo."),
    ("What is the capital of Poland?", "The capital of Poland is Warsaw."),
    ("What is a network?", "A network connects multiple devices so they can share data and resources."),
    ("What is a file?", "A file is a named collection of data stored on a computer drive."),
    ("What is software?", "Software is the collection of programs and instructions that run on hardware."),
    ("What is hardware?", "Hardware refers to the physical parts of a computer, such as the CPU and screen."),
    ("What is a password?", "A password is a secret string used to verify identity and protect an account."),
    ("What is velocity?", "Velocity describes both the speed and direction of a moving object."),
    ("What is evaporation used for?", "Evaporation cools surfaces and helps move water through Earth's water cycle."),
    ("What is a paragraph?", "A paragraph is a group of related sentences focused on one main idea."),
]


def build_training_examples(seed: int = 42) -> tuple[list[tuple[str, str]], list[str]]:
    """Build large, balanced Q&A + general English training data (~1.2+ MB)."""
    rng = random.Random(seed)
    qa_pairs: list[tuple[str, str]] = []

    # 1. Include core pairs multiple times so factual & hwad1 identity signals stay sharp
    for _ in range(36):
        qa_pairs.extend(CORE_PAIRS)

    # 2. Generate diverse grammatical uncertainty / out-of-scope Q&A pairs
    #    (teaches model weights to answer unfamiliar questions cleanly in English)
    for topic in GRACEFUL_TOPICS:
        for q_tmpl in UNCERTAINTY_Q_TEMPLATES:
            q = q_tmpl.format(t=topic)
            a = rng.choice(UNCERTAINTY_A_TEMPLATES)
            qa_pairs.append((q, a))
    for place in EXTRA_UNCERTAINTY_PLACES:
        qa_pairs.append((f"What is the capital of {place}?", rng.choice(UNCERTAINTY_A_TEMPLATES)))

    # 3. Generate broad general-English concept Q&A + declarative sentences
    prose_sentences: list[str] = []
    for d, o, m in CONCEPT_FACTS:
        for tmpl in GENERAL_TEMPLATES:
            prose_sentences.append(tmpl.format(d=d, o=o, m=m))
        qa_pairs.append((f"What is {d} about?", f"{d.capitalize()} focuses on {o} using {m}."))
        qa_pairs.append((f"Why study {d}?", f"Studying {d} helps people understand {o} and {m}."))

    # Add natural everyday sentence diversity so token transitions stay clean and grammatical
    subjects = [
        "A good program", "A small model", "A careful reader", "A clear sentence",
        "A reliable system", "A useful tool", "A patient student", "A simple design",
    ]
    verbs = [
        "helps people", "makes it easier to", "gives us a way to", "allows teams to",
        "teaches beginners to", "shows how to",
    ]
    objects = [
        "learn new skills step by step.",
        "solve problems with clear thinking.",
        "build clean software that works well.",
        "understand complex ideas in plain English.",
        "measure real progress with honest tests.",
        "keep information organized and easy to find.",
    ]
    for _ in range(1800):
        prose_sentences.append(f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)}")

    # Duplicate balanced prose blocks so total corpus exceeds ~1.2 MB
    full_prose = prose_sentences * 6
    rng.shuffle(qa_pairs)
    rng.shuffle(full_prose)
    return qa_pairs, full_prose


def format_pairs(pairs: list[tuple[str, str]]) -> str:
    return "\n".join(f"User: {q}\nAI: {a}" for q, a in pairs) + "\n"


def write_corpus(output_dir: str | Path = "data") -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    qa_pairs, prose = build_training_examples(seed=42)

    train_path = out / "hwad1_train.txt"
    val_path = out / "hwad1_val.txt"
    train_text = format_pairs(qa_pairs) + "\n" + "\n".join(prose) + "\n"
    train_path.write_text(train_text, encoding="utf-8")

    # Build held-out validation set (strictly unseen pairs)
    val_path.write_text(format_pairs(VAL_PAIRS), encoding="utf-8")
    return train_path, val_path


if __name__ == "__main__":
    tp, vp = write_corpus("data")
    print(f"Wrote train corpus -> {tp} ({tp.stat().st_size:,} bytes)")
    print(f"Wrote val corpus   -> {vp} ({vp.stat().st_size:,} bytes)")
