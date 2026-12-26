#!/usr/bin/env python3
"""Chat with Kaden Mini. Needs: numpy and the tbin 1.1.0 wheel.
Usage: python3 chat_kaden.py [model.tbin]
Maths is computed exactly. Unsure questions are sent to Wikipedia automatically."""
import ast
import json
import operator
import re
import sys
import urllib.parse
import urllib.request
import numpy as np
import code_library
from tbin.reader import TBinReader
from tbin.quant import dequantize_q4_0

path = sys.argv[1] if len(sys.argv) > 1 else "kaden-mini-1.3-10m-q4.tbin"
W = {}
with TBinReader(path) as r:
    for n in r.tensor_names():
        e = r.get_entry(n)
        raw, shape = r.read_tensor_bytes(n, verify_checksum=True), r.get_shape(n, e)
        W[n] = dequantize_q4_0(raw, shape) if e.dtype.name == "Q4_0" else np.frombuffer(raw, np.float32).reshape(shape)
    meta = r.metadata

vocab = [bytes([i]) for i in range(256)]
rank = {}
for i, s in enumerate(meta["tokenizer.ggml.merges"]):
    a, b = map(int, s.split())
    vocab.append(vocab[a] + vocab[b])
    rank[a, b] = i

def encode(text):
    ids = list(text.encode())
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, 1e9))
        if pair not in rank:
            break
        out, i = [], 0
        while i < len(ids):
            if tuple(ids[i:i + 2]) == pair:
                out.append(256 + rank[pair]); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids

def norm(x, g):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g

def rope(x):
    t = x.shape[1]
    f = np.outer(np.arange(t), 10000.0 ** (-np.arange(0, 48, 2) / 48)).astype(np.float32)
    c, s, a, b = np.cos(f), np.sin(f), x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = a * c - b * s, a * s + b * c
    return out

def next_token(ids):
    """Return (token, log-probability)."""
    t = len(ids)
    x = W["tok_emb"][ids]
    mask = np.triu(np.full((t, t), -1e9, np.float32), 1)
    for i in range(8):
        p = f"l{i}."
        h = norm(x, W[p + "an_g"])
        q, k, v = [(h @ W[p + n]).reshape(t, 6, 48).transpose(1, 0, 2) for n in ("wq", "wk", "wv")]
        q, k = rope(norm(q, W[p + "qn_g"])), rope(norm(k, W[p + "kn_g"]))
        a = q @ k.transpose(0, 2, 1) / 48 ** 0.5 + mask
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(1, 0, 2).reshape(t, 288) @ W[p + "wo"]
        h = norm(x, W[p + "fn_g"])
        g = h @ W[p + "wg"]
        g = g / (1 + np.exp(-np.clip(g, -30, 30)))
        x = x + (g * (h @ W[p + "wu"])) @ W[p + "wd"]
    z = norm(x[-1], W["fn_g"]) @ W["tok_emb"].T
    z = z - z.max()
    t_best = int(z.argmax())
    return t_best, float(-np.log(np.exp(z).sum()))

def generate(question, limit=100):
    """Return (answer, confidence). Confidence near 0 means the model is sure."""
    scores = []
    ids, out = encode(f"User: {question}\nAI: "), []
    while len(ids) + len(out) < 128 and len(out) < limit:
        token, lp = next_token(ids + out)
        scores.append(lp)
        if token == 0:  # end-of-answer marker
            break
        out.append(token)
        text = b"".join(vocab[i] for i in out)
        if text.endswith(b"\n") and not text.startswith(b"def "):
            break
    answer = b"".join(vocab[i] for i in out).decode(errors="replace").strip()
    return answer, min(scores, default=-99.0)

# ---- exact maths (no model needed) ----
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
       ast.USub: operator.neg, ast.UAdd: operator.pos}

def evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("too large")
        return OPS[type(node.op)](left, right)
    raise ValueError("not arithmetic")

def maths(question):
    q = question.lower().strip().rstrip("?=. ")
    q = re.sub(r"^(what is|what's|calculate|compute|solve|how much is)\s+", "", q)
    q = re.sub(r"^half of\s*(?=\d)", "1/2*", q)
    q = re.sub(r"(?<=\d),(?=\d{3})", "", q)
    q = re.sub(r"(\d+(?:\.\d+)?)\s*% of\s*", r"\1/100*", q)
    q = re.sub(r"(?:the\s+)?square root of\s*(\d+(?:\.\d+)?)", r"(\1**0.5)", q)
    for word, sym in (("multiplied by", "*"), ("divided by", "/"), ("to the power of", "**"),
                      ("plus", "+"), ("minus", "-"), ("times", "*"), ("squared", "**2"), ("^", "**")):
        q = q.replace(word, sym)
    q = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", q)
    if len(q) > 100 or not re.fullmatch(r"[\d\s.+\-*/%()]+", q) or not re.search(r"[+\-*/%]", q):
        return None
    try:
        value = evaluate(ast.parse(q.strip(), mode="eval").body)
        if isinstance(value, float):
            value = int(value) if value.is_integer() else round(value, 10)
        return str(value)
    except ZeroDivisionError:
        return "You cannot divide by zero."
    except (SyntaxError, ValueError, OverflowError, TypeError):
        return None

# ---- automatic online research ----
def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "KadenMini/1.2"})
    with urllib.request.urlopen(req, timeout=10) as res:
        return json.load(res)

def research(question):
    topic = re.sub(r"^(who|what|where|when|why|how)('s| is| are| was| were| do| does| did| many| much)?\s+|^(tell me about|explain|define|describe)\s+",
                   "", question.strip().rstrip("?."), flags=re.I)
    api = "https://en.wikipedia.org/w/api.php?"
    try:
        hits = get_json(api + urllib.parse.urlencode({"action": "query", "list": "search",
               "srsearch": topic or question, "srlimit": 1, "format": "json"}))["query"]["search"]
        if not hits:
            return "I searched online but found nothing useful. Try different words."
        title = hits[0]["title"]
        pages = get_json(api + urllib.parse.urlencode({"action": "query", "prop": "extracts",
                "exintro": 1, "explaintext": 1, "exsentences": 3, "titles": title, "format": "json"}))["query"]["pages"]
        text = next(iter(pages.values())).get("extract", "").strip()
        link = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        return f"{text}\n(Source: Wikipedia, {link})"
    except (OSError, ValueError, KeyError):
        return "I could not reach the internet to research that."

# ---- choose who answers ----
STOP = set("what who where when why how is are the a an of do does did can you me i my about tell explain describe define".split())
THRESHOLD = -0.7

def words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP}

def ask(question):
    result = maths(question)
    if result is not None:
        return result
    snippet = code_library.find(question)
    if snippet:
        return snippet
    answer, confidence = generate(question)
    low = question.lower()
    sure = confidence > THRESHOLD and "i do not know" not in answer.lower()
    if answer.startswith("def "):
        try:
            ast.parse(answer)
        except SyntaxError:
            sure = False
    elif re.match(r"(what|who|where|when|tell me about|explain|define|describe)\b", low) and "Kaden" not in answer:
        sure = sure and bool(words(question) & words(answer))
    if sure and answer.startswith("def "):
        answer = "# Written by the model, not tested\n" + answer
    return answer if sure else research(question)

if __name__ == "__main__":
    print("Kaden Mini. Type 'quit' to exit.")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() == "quit":
            break
        if q:
            print("Kaden Mini:", ask(q))
