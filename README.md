# Kaden Mini source code

Needs Python 3, numpy and the tbin 1.1.0 wheel (bundled at
`wheels/tbin-1.1.0-py3-none-any.whl`). The base checkpoint
`kaden-mini-1.3-10m-q4.tbin` is included in this folder.

    pip install numpy wheels/tbin-1.1.0-py3-none-any.whl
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
every push and supports manual runs. The base checkpoint
`kaden-mini-1.3-10m-q4.tbin` and the `tbin` wheel under `wheels/` are included in
the repository (or `KADEN_BASE` can point to another path). The `train` job
resumes **the existing `train2.py`** until 100,000 optimizer steps or a five-hour
job budget, then records 20 challenging prompts and the model's actual generated
answers in `reports/hard_questions_answers.txt`. The `ck2.pkl` checkpoint is
cached between runs so later runs continue from the last step. The checkpoint and
report are uploaded as a workflow artifact. Progress is streamed live to the job
log every 10 seconds as `[train2] step N/100000 (x%) | loss ... | steps/s`.

The CI trainer runs with the full `BATCH=16` (override with the `BATCH`
environment variable). At the hosted runner's observed ~1.38 steps/s the 100,000
steps need roughly 20 hours of CPU time, so the job stops at its five-hour budget,
saves `ck2.pkl` to the Actions cache, and the 6-hour `schedule` trigger (plus
`workflow_dispatch`) resumes from the cached step on the next run until 100,000
optimizer steps are reached. Runs are serialized via `concurrency` so two runs do
not train from the same checkpoint.

Important limitations:

- `train2.py` is a NumPy CPU trainer and `ev.py` loads the existing `.tbin` base
  checkpoint. If the checkpoint or the `tbin` runtime is missing, the training job
  intentionally skips training and reports a notice. The workflow does not
  fabricate weights or claim a successful training run.
- GitHub's standard `ubuntu-latest` runner does not guarantee 16 GB RAM. If your
  GitHub account has access to a 16-GB-or-larger hosted runner, set the repository
  Actions variable `KADEN_RUNNER` to its documented label.
- The five-hour budget is a cutoff, not a guarantee that 100,000 steps will fit.
  Runtime depends on the CPU, sequence lengths, and training data.
- A 10M-parameter model trained on this project's limited data cannot honestly
  be expected to surpass Qwen 4B, GPT-6, or another much larger pretrained
  model across coding, reasoning, and mathematics. The workflow reports
  training progress and raw answers; it does not certify a benchmark score.

### Opt-in 1B tier (100,000 steps)

`configs/tiers/05_1b.yaml` defines `hwad-1b` with 1,254,194,688 parameters. The
`train-1b-100k` workflow job is opt-in and runs `scripts/train_pytorch_tier` on
that config for 100,000 steps with a five-hour wall-clock budget, checkpoint
caching, bf16, gradient checkpointing, and artifact upload. It requires:

- an 80 GB-VRAM GPU runner (a 1.25B model needs ~20 GB for weights, gradients and
  AdamW states before activations), configured as the repository variable
  `KADEN_GPU_RUNNER`; and
- repository variable `KADEN_ENABLE_1B=true`.

Hosted `ubuntu-latest` runners have no CUDA device, so the 1B job never runs
there. The same pattern gates the from-scratch 10M PyTorch job
(`KADEN_ENABLE_FROM_SCRATCH=true` + `KADEN_GPU_RUNNER`).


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
