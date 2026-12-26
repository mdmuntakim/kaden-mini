# Kaden AI source code

This repository contains the legacy NumPy prototype and a separate PyTorch 100M-parameter training tier. The 100M tier is the recommended from-scratch model described below; it does not require the legacy `.tbin` checkpoint.

    pip install numpy tbin-1.1.0-py3-none-any.whl
    python3 chat_kaden.py                 # chat
    TOTAL=2000 python3 train2.py          # continue training (saves ck2.pkl)
    python3 export.py                     # ck2.pkl -> kaden-mini-new.tbin

- chat_kaden.py: inference, calculator, Wikipedia research (not yet run online)
- code_library.py: tested snippets used before the model
- ev.py: loads the model; train2.py: training loop (NumPy, CPU)
- data_new.py, data2.py, data4.py, code4.py: generated training data
- t2.py: held-out tests

Training starts from the .tbin weights (4-bit), with a fresh optimizer, so it
will not reproduce the original training run exactly. Each run of train2.py
stops after about 4 minutes; run it again to continue. TOTAL is the target step.


## GitHub Actions: CI and resumable training

The workflow at `.github/workflows/train-and-test.yml` runs focused model tests on
every push and supports manual runs. If the required base checkpoint
`kaden-mini-1.3-10m-q4.tbin` is present in the repository (or `KADEN_BASE` is
configured in the workflow environment), it resumes **the existing `train2.py`**
until 100,000 optimizer steps or a five-hour job budget, then records 20
challenging prompts and the model's actual generated answers in
`reports/hard_questions_answers.txt`. The checkpoint and report are uploaded as
a workflow artifact.

Important limitations:

- `train2.py` is a NumPy CPU trainer and `ev.py` loads an existing `.tbin` base
  checkpoint. This repository bundles the legacy base checkpoint
  `kaden-mini-1.3-10m-q4.tbin` and the `tbin` runtime wheel under `wheels/` so
  the legacy demo job can run; the workflow still skips it with a notice if
  either is missing. The workflow does not fabricate weights or claim a
  successful training run.
- GitHub's standard `ubuntu-latest` runner does not guarantee 16 GB RAM. If your
  GitHub account has access to a 16-GB-or-larger hosted runner, set the repository
  Actions variable `KADEN_RUNNER` to its documented label.
- The five-hour budget is a cutoff, not a guarantee that 100,000 steps will fit.
  Runtime depends on the CPU, sequence lengths, and training data.
- A 100M-parameter model cannot honestly be expected to surpass GPT-6, Qwen 4B, or another much larger pretrained model across coding, reasoning, and mathematics without compelling independent benchmark evidence. The workflow reports
  training progress and raw answers; it does not certify a benchmark score.


## Kaden Task Mode (multi-file coding)

`CodeIntelligenceAssistant.run_task(...)` adds a guarded repository workflow:

1. Ask the model for a plan and assumptions.
2. Ask it to produce complete files in a strict `<file path="...">` format.
3. Reject absolute paths, `..` traversal, protected directories, duplicate paths, and oversized files.
4. Write each file atomically and parse generated Python with `ast` (without executing it).
5. Optionally run the repository's fixed `python -m pytest -q` command when the caller opts in.

Example (after constructing the assistant and loading a model/tokenizer):

```python
result = assistant.run_task(
    "Build a small Flask API with CRUD endpoints and tests",
    workspace="./my-project",
    run_tests=True,
    max_new_tokens=4096,
)
print(result["status"], result["files"], result["tests"])
```

Task Mode improves workflow reliability; it does not make a small base model intrinsically
more knowledgeable. Generated code must be reviewed before execution or deployment.

## Active GitHub Actions build: 10M from-scratch tier

The workflow builds `configs/tiers/03_10m.yaml` (9,998,880 parameters; 6 layers,
hidden 320, 8,192 vocab; target 250M tokens = 61,036 optimizer steps at batch 4
x 1,024 tokens). It runs on hosted `ubuntu-latest` CPU when no GPU runner is
configured, uses CUDA automatically if `KADEN_RUNNER` points at a GPU runner, and
resumes from cached checkpoints across 6-hourly scheduled runs.

## 100M-parameter training (reference config only)

See [`KADEN_100M_TRAINING.md`](KADEN_100M_TRAINING.md) for the 100,094,208-parameter tier, the recommended 61,093-step / ~2.0B-token pretraining plan, five-hour resumable GitHub Actions sessions, and the GPU/corpus requirements. Training is opt-in and does not run on ordinary CPU-only GitHub runners.
