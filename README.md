# SparseSpec4RL: accelerating RL rollouts with sparse self-speculative decoding

MIT 6.5940 final project by David Coll Leon, Dylan Le Nguyen, Eduardo Hernandez and Harrison Liang.

In GRPO training of reasoning models, generating rollouts takes about three quarters of every step, and
long chains of thought make decoding memory-bound. [SparseSpec](README_SparseSpec.md) (Zhao, Tang et al.,
MLSys 2026) speeds up decoding without a separate draft model: the model drafts for itself with sparse
attention over 5% of its KV cache, and full attention verifies the drafts. Because the drafter is the
current policy, it never goes stale as RL updates the weights, and because verification is exact, rollouts
keep the same distribution as normal decoding.

This repo turns SparseSpec into a rollout engine for [verl](https://github.com/volcengine/verl) and
measures it in GRPO training of Qwen3-0.6B on MATH, against verl's stock vLLM rollouts.

## Results

One H100 80GB, Qwen3-0.6B (thinking mode), MATH levels 3–5, GRPO with 64 prompts × 8 samples,
temperature 1.0, responses up to 8,192 tokens, 100 steps, one seed per arm.

| | vLLM | SparseSpec | |
|---|---|---|---|
| Rollout time, replay of one batch (same checkpoint and prompts), step 100 | 422.6 s (eager) / 401.2 s (CUDA graphs) | 286.8 s | **1.47×** / **1.40×** |
| Throughput, replay, step 100 | 5,165 tok/s | 7,818 tok/s | |
| Accepted drafts per verify cycle, of 8 (bonus token not counted) | | 5.43 mean over training | paper: 6.16 |
| Mean training step | 590.5 s | 482.4 s | |
| 100 training steps | 16.4 h | 13.4 h | **1.22×** |
| MATH-500 pass@1 at step 100 (95% CI ±3.5 points) | 66.3% | 67.9% | |

vLLM's own n-gram speculation reaches 1.32×. On the same weights and prompts, none of 24 tests (reward,
length, truncation; Bonferroni-corrected) finds a difference between SparseSpec's outputs and vLLM's.
Every number is in [`results_h100/figures/numbers.md`](results_h100/figures/numbers.md).

![Replay speedup](results_h100/figures/fig1_replay_speedup.png)
![Training wall clock](results_h100/figures/fig4_wallclock.png)

## Reproduce

Redraw every figure and table from the committed results (no GPU, about a minute; needs python3 with
numpy and matplotlib):

```bash
STAGES=figures bash run_all.sh
```

Rerun the whole experiment (about 37 hours on one H100 80GB; run it inside tmux):

```bash
export CUDA_HOME=/usr/local/cuda-12.6     # a CUDA 12.x toolkit with nvcc; the engine compiles its kernels
bash run_all.sh
```

`run_all.sh` runs these stages in order; `STAGES="..."` picks a subset:

| Stage | What | Time on an H100 |
|---|---|---|
| `setup` | conda envs `verl-baseline` (stock vLLM 0.9.1, verl 0.5.0) and `verl-sparsespec` (SparseSpec engine, patched verl) | 1–2 h |
| `data` | MATH levels 3–5 train split and MATH-500, to parquet | minutes |
| `train_vllm` | 100 GRPO steps with vLLM rollouts, then weight-only checkpoints | ~16.4 h |
| `train_sparsespec` | 100 GRPO steps with SparseSpec rollouts (async CPU scheduling) | ~13.4 h |
| `eval` | MATH-500 pass@1 at steps 0, 25, 50, 75, 100, stock vLLM for both arms | ~3.5 h |
| `replay` | steps 25 and 100 through vLLM eager, vLLM + CUDA graphs, vLLM n-gram and SparseSpec | ~2 h |
| `collect` | gathers training and eval outputs into `results_rerun/` | seconds |
| `figures` | `analysis/make_figures.py`: figures and `numbers.md` | a minute |

Requirements: Linux, an 80 GB NVIDIA GPU, conda, a CUDA 12.x toolkit, gcc ≥ 9.3, about 120 GB of disk,
and access to Hugging Face. A rerun writes to `results_rerun/`, laid out like `results_h100/`.

The step-1 comparison in `fig7` (synchronous engine, async with one CUDA queue) comes from diagnostic runs
kept in `results_h100/logs/`; `run_all.sh` doesn't repeat them.

## What's where

| Path | What |
|---|---|
| `run_all.sh` | the one-command pipeline above |
| `serve/rl/` | the RL rollout engine: persistent SparseSpec engine with in-place weight reload, target log-probs, a vLLM-compatible EOS/length contract, async CPU scheduling and KV-offload admission control |
| `integration/` | the verl 0.5.0 patch (one branch in `_build_rollout`), the env build, and the correctness checks against HF and stock vLLM |
| `baseline/` | the shared GRPO config (`config/grpo_base.sh`), training, checkpoint merge and MATH-500 eval scripts ([README](baseline/README.md)) |
| `replay/` | rollout replay: same checkpoint and prompts through each engine, plus the distribution tests ([README](replay/README.md)) |
| `analysis/make_figures.py` | every figure and `numbers.md` |
| `results_h100/` | outputs of the run the report uses ([README](results_h100/README.md)) |
| `serve/` (rest), `3rdparty/`, `eval/`, `scripts/` | the SparseSpec engine and its kernels, from the upstream project ([README](README_SparseSpec.md)) |
| `RUNBOOK.md`, `STATUS.md`, `HANDOFF.md` | design notes from before the GPU runs: memory planning, the correctness checks, fairness between the arms |

## Credits

The SparseSpec engine (`serve/`, `3rdparty/`) is from Zhao, Tang et al., *Accelerating Large-Scale
Reasoning Model Inference with Sparse Self-Speculative Decoding*, MLSys 2026
([arXiv:2512.01278](https://arxiv.org/abs/2512.01278)); its original README is
[README_SparseSpec.md](README_SparseSpec.md). Training uses [verl](https://github.com/volcengine/verl)
0.5.0 and [vLLM](https://github.com/vllm-project/vllm) 0.9.1.
