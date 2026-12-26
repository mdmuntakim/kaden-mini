# Kaden 100M: recommended training plan

## Model

The existing `configs/tiers/04_100m.yaml` defines a dense decoder-only transformer with **100,094,208 parameters**: 12 layers, hidden size 768, 12 query heads, 4 KV heads, SwiGLU width 2048, 32k maximum vocabulary, 2,048-token context, and tied token embeddings.

## Recommended pretraining target

- Target: **2,001,884,160 training tokens** (20 tokens per parameter).
- Micro-batch: 2 sequences per optimizer process.
- Gradient accumulation: 8 micro-batches.
- Effective global batch: 16 sequences per optimizer step on one process.
- Sequence length: 2,048.
- Tokens per optimizer step: 32,768.
- Recommended optimizer steps: **61,093** (2,001,895,424 token presentations; the tiny rounding difference is expected).
- Learning rate: 3e-4 peak, 3,000-step warmup, cosine decay.
- Precision: BF16 on supported CUDA GPUs; activation/gradient checkpointing enabled.
- Checkpoint cadence: every 250 steps, with full optimizer and RNG state for resume.

The 61,093 figure assumes one training process and effective batch 16. If distributed world size is greater than one, effective tokens per step and the step count needed for the same token budget must be recalculated. Do not keep the same step count and silently multiply the token budget.

## Five-hour sessions

The workflow enforces a 17,900-second wall-clock limit per run and resumes from `last.pt`. A five-hour run is a session limit, **not a promise that all 61,093 steps fit in five hours**. The scaling estimator's rough compute estimate is about 0.85 H100-80GB GPU-hours at its stated 40% utilization assumption; real speed depends on hardware, kernels, batch size, evaluation and I/O.

## Data requirement

The included sample text files are development data, not a 2-billion-token pretraining corpus. The opt-in GitHub job therefore requires the user to supply a properly licensed, cleaned corpus in `data/large_corpus/*.txt` with at least 2,001,884,160 tokenized training tokens. It fails closed if that requirement is not met rather than pretending a small sample was a full pretraining run. The shard builder saves the exact BPE merges as `data/shards/tokenizer.json`; preserve that file with the checkpoint for inference. Build and verify a tokenizer/corpus pipeline appropriate to the data before a production run.

## GitHub Actions

The CI validation job runs on pushes. Actual training is opt-in and needs repository variables:

- `KADEN_ENABLE_100M_TRAINING=true`
- `KADEN_GPU_RUNNER` set to a self-hosted or otherwise available CUDA runner label with at least 16 GiB GPU memory (more is recommended).

A normal GitHub-hosted `ubuntu-latest` runner does not guarantee a GPU. The workflow stores the latest checkpoint in the Actions cache and uploads checkpoint/metrics as a run artifact. Keep a durable copy of artifacts: cache entries are not a permanent model registry.

## Reasoning and coding quality

A 100M parameter model can be made more useful through high-quality, deduplicated, carefully licensed code, math, science, instruction and multi-step reasoning examples, followed by supervised instruction tuning and rigorous held-out evaluation. The included next-token pretraining script alone does not implement a complete reasoning curriculum, preference optimization, tool-use policy training, or proof of advanced reasoning. Those require separate datasets, training stages and benchmarks. Never claim it beats GPT or 100B-class models without reproducible evaluations.

## Reasoning-focused post-training (recommended next stage; not automated here)

After base pretraining, use a separate supervised fine-tuning stage on roughly 4,000-8,000 optimizer steps as an initial experiment (not a universal optimum). Build the mixture around verified worked solutions in arithmetic and algebra, logic and constraint satisfaction, science explanations, code generation/debugging/unit tests, instruction following, and tool-use traces. Include concise answers and explicit intermediate steps; filter incorrect or unverifiable chains rather than rewarding verbosity. Keep a held-out benchmark split and deduplicate by problem/source before training.

A later preference-optimization experiment of roughly 1,000-2,000 steps may improve answer selection if high-quality chosen/rejected pairs and a validated trainer are available. Neither SFT nor preference optimization is currently implemented in the automated workflow; the implemented 61,093-step job is next-token pretraining only. Treat those post-training step counts as starting experiments and select checkpoints using held-out accuracy, pass@1 on coding tasks, calibration, and regression tests.


## Build time estimate

The plan is 61,093 optimizer steps over 2.0B tokens (6 * N * D = 1.20e18 training FLOPs, plus attention overhead):

| Hardware | Effective BF16 throughput (assumed) | Pure compute time | Realistic wall time (incl. eval/ckpt) | GitHub 5-hour sessions |
|---|---|---|---|---|
| H100 80GB SXM | ~395 TFLOP/s (40% MFU) | ~0.85 GPU-h (~51 min) | ~1.5-2.5 h | 1 |
| A100 80GB | ~125 TFLOP/s (40% MFU) | ~2.7 GPU-h | ~3-4 h | 1 |
| RTX 4090 24GB | ~60 TFLOP/s (35% MFU) | ~5.6 GPU-h | ~7-10 h | 2-3 |
| L4 24GB | ~40 TFLOP/s (30% MFU) | ~8.4 GPU-h | ~10-14 h | 3-4 |
| T4 16GB (FP16) | ~20 TFLOP/s | ~17 GPU-h | ~20-28 h | 5-7 |
| GitHub ubuntu-latest (CPU, no GPU) | - | not feasible (months) | - | - |

The pure-compute figures are lower bounds; real time depends on GPU, kernels, batch size, evaluation, checkpoint I/O and session restarts.

Important build prerequisite: `scripts/prepare_shards.py` currently uses the pure-Python `PureBPE` to tokenize the whole corpus. It is fine for the small sample/test data but is far too slow for a 2B-token corpus (and the workflow has no shard cache), so the 100M job will spend its session tokenizing unless a fast tokenizer/shard pipeline (e.g. HuggingFace `tokenizers` or a pre-built shard artifact) is supplied. A licensed, cleaned corpus of at least 2,001,884,160 tokens is also not included in this repository.
