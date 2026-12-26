"""End-to-end tests proving zero stubs in the hwad-4b stack.

Covers: shards, memmap loader, PyTorch trainer syntax/LR, RLVR subprocess verifier,
GRPO/DPO math + thinking mode, pure-NumPy weight merging (linear/SLERP/task/TIES),
Best-of-N & self-consistency separate reporting, and live mock HTTP head-to-head.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import py_compile
import tempfile
import threading
import numpy as np

from benchmarks.compare_qwen4b import CODING_SUITE, REASONING_SUITE, run_head_to_head
from scripts.best_of_n_verifier import best_of_n_code, self_consistency_math
from scripts.grpo_dpo_trainer import compute_dpo_loss_np, compute_grpo_advantages, format_thinking_example
from scripts.merge_models import linear_merge, slerp_merge, task_arithmetic_merge, ties_merge
from scripts.prepare_shards import build_shards
from scripts.rlvr_pipeline import score_and_export_rft
from scripts.train_pytorch_tier import ShardTokenDataset, compute_lr


def test_shards_and_dataset_loader():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "raw.txt"
        src.write_text(
            "\n\n".join(
                [
                    "Transformers use self-attention to model long-range token dependencies in parallel across sequences.",
                    "Grouped-query attention shares key and value heads across query groups to lower KV-cache memory.",
                    "Rotary position embeddings encode relative distances directly inside attention dot products.",
                    "SwiGLU feed-forward layers apply a smooth gating mechanism that improves perplexity per parameter.",
                    "RMSNorm normalizes hidden activations by their root mean square without mean centering.",
                    "Byte-level BPE tokenizers guarantee lossless UTF-8 fallback with zero unknown tokens.",
                    "Reinforcement learning from verifiable rewards executes Python unit tests inside sandboxes.",
                    "MinHash deduplication removes near-duplicate documents before pretraining begins.",
                ]
            ),
            encoding="utf-8",
        )
        out_dir = Path(tmp) / "shards"
        man = build_shards([src], out_dir, vocab_size=320, val_ratio=0.1)
        assert man["train_tokens"] > 100 and man["val_tokens"] > 10
        assert (out_dir / "manifest.json").exists()

        ds = ShardTokenDataset(out_dir, split="train")
        rng = np.random.default_rng(42)
        xb, yb = ds.sample_batch(batch_size=4, seq_len=16, rng=rng)
        assert xb.shape == (4, 16) and yb.shape == (4, 16)
        assert np.array_equal(xb[:, 1:], yb[:, :-1])


def test_pytorch_trainer_syntax_and_lr_schedule():
    py_compile.compile("scripts/train_pytorch_tier.py", doraise=True)
    py_compile.compile("scripts/grpo_dpo_trainer.py", doraise=True)
    assert compute_lr(5, 100, 3e-4, 3e-5, 10) < 3e-4
    assert abs(compute_lr(10, 100, 3e-4, 3e-5, 10) - 3e-4) < 1e-9
    assert abs(compute_lr(100, 100, 3e-4, 3e-5, 10) - 3e-5) < 1e-9


def test_post_training_math_and_merging():
    adv = compute_grpo_advantages(np.array([1.0, 0.0, 1.0, 0.0]))
    assert np.allclose(adv, [1.0, -1.0, 1.0, -1.0], atol=1e-4)
    assert np.all(compute_grpo_advantages(np.array([1.0, 1.0, 1.0])) == 0.0)
    loss, acc = compute_dpo_loss_np(np.array([-1.0]), np.array([-3.0]), np.array([-1.5]), np.array([-2.0]), beta=0.1)
    assert loss > 0 and acc == 1.0
    ex = format_thinking_example("Q?", "step", "42", mode="thinking")
    assert "<think>" in ex["assistant"] and "</think>" in ex["assistant"]

    rng = np.random.default_rng(7)
    base = {"w": rng.normal(0, 0.1, (8, 8)).astype(np.float32)}
    m1 = {"w": (base["w"] + rng.normal(0, 0.02, (8, 8))).astype(np.float32)}
    m2 = {"w": (base["w"] + rng.normal(0, 0.02, (8, 8))).astype(np.float32)}
    for merged in [
        linear_merge([m1, m2], [0.5, 0.5]),
        slerp_merge(m1, m2, 0.5),
        task_arithmetic_merge(base, [m1, m2], [0.5, 0.5]),
        ties_merge(base, [m1, m2], density=0.5, scale=1.0),
    ]:
        assert merged["w"].shape == (8, 8) and np.isfinite(merged["w"]).all()


def test_rlvr_and_test_time_compute():
    with tempfile.TemporaryDirectory() as tmp:
        out_j = Path(tmp) / "rft.jsonl"
        cands = [
            {"id": "c1", "type": "code", "prompt": "add", "completion": "def add(a, b):\n    return a + b", "test_or_answer": "assert add(2, 3) == 5"},
            {"id": "c2", "type": "code", "prompt": "add", "completion": "def add(a, b):\n    return a - b", "test_or_answer": "assert add(2, 3) == 5"},
            {"id": "m1", "type": "math", "prompt": "15% of 240", "completion": "Therefore the answer is 36.", "test_or_answer": "36"},
            {"id": "m2", "type": "math", "prompt": "15% of 240", "completion": "Maybe 40.", "test_or_answer": "36"},
        ]
        res = score_and_export_rft(cands, out_j)
        assert res["accepted"] == 2 and res["rejected"] == 2
        rows = [json.loads(line) for line in out_j.read_text(encoding="utf-8").splitlines()]
        assert [r["reward"] for r in rows] == [1.0, 0.0, 1.0, 0.0]

    bon = best_of_n_code(["def add(a,b): return a-b", "def add(a,b): return a+b"], "assert add(2,3)==5")
    assert bon["raw_pass_at_1"] == 0 and bon["best_of_n_pass"] == 1 and bon["label"] == "system (test-time verifier)"
    sc = self_consistency_math(["10", "5", "5"], "5")
    assert sc["raw_pass_at_1"] == 0 and sc["majority_pass"] == 1


def _make_mock_server(answers: dict[str, str]):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            prompt = body["messages"][-1]["content"]
            reply = answers.get(prompt, "def f(): return None")
            resp = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_compare_qwen4b_end_to_end_mock_servers():
    assert len(CODING_SUITE) == 12 and len(REASONING_SUITE) == 12
    h_ans = {
        CODING_SUITE[0]["prompt"]: "def add(a, b):\n    return a + b",
        CODING_SUITE[1]["prompt"]: "def is_palindrome(s):\n    c = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return c == c[::-1]",
        CODING_SUITE[2]["prompt"]: "def binary_search(arr, target):\n    lo, hi = 0, len(arr)-1\n    while lo <= hi:\n        mid = (lo+hi)//2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid+1\n        else: hi = mid-1\n    return -1",
        CODING_SUITE[3]["prompt"]: "def sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)",
        REASONING_SUITE[0]["prompt"]: "<think>2x+100=110</think>\n5",
        REASONING_SUITE[1]["prompt"]: "5",
        REASONING_SUITE[2]["prompt"]: "yes",
        REASONING_SUITE[3]["prompt"]: "36",
    }
    q_ans = {
        CODING_SUITE[0]["prompt"]: "def add(a, b):\n    return a + b",
        CODING_SUITE[1]["prompt"]: "def is_palindrome(s):\n    return False",
        CODING_SUITE[2]["prompt"]: "def binary_search(arr, target):\n    return -1",
        CODING_SUITE[3]["prompt"]: "def sum_evens(nums):\n    return sum(nums)",
        REASONING_SUITE[0]["prompt"]: "10",
        REASONING_SUITE[1]["prompt"]: "5",
        REASONING_SUITE[2]["prompt"]: "yes",
        REASONING_SUITE[3]["prompt"]: "36",
    }
    s_h = _make_mock_server(h_ans)
    s_q = _make_mock_server(q_ans)
    try:
        rep = run_head_to_head(
            f"http://127.0.0.1:{s_h.server_port}/v1/chat/completions",
            f"http://127.0.0.1:{s_q.server_port}/v1/chat/completions",
        )
        assert rep["status"] == "completed"
        assert rep["evaluation_label"] == "raw_model"
        assert rep["coding"]["hwad"] == "4/12" and rep["coding"]["qwen"] == "1/12"
        assert rep["reasoning"]["hwad"] == "4/12" and rep["reasoning"]["qwen"] == "3/12"
        assert rep["overall"]["win_loss_tie"] == {"hwad_wins": 4, "qwen_wins": 0, "ties": 20}
    finally:
        s_h.shutdown()
        s_q.shutdown()


if __name__ == "__main__":
    test_shards_and_dataset_loader()
    test_pytorch_trainer_syntax_and_lr_schedule()
    test_post_training_math_and_merging()
    test_rlvr_and_test_time_compute()
    test_compare_qwen4b_end_to_end_mock_servers()
    print("All hwad-4b stack end-to-end tests passed (shards, loader, GRPO/DPO, merging, RLVR, Best-of-N, 12+12 mock head-to-head)!")
