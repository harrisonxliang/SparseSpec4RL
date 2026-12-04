# Rollout replay

The replay experiments of the proposal (section 3.3, Table 1). A training
step's rollout depends only on the current weights, so it can be reproduced
offline: load a saved checkpoint, generate one RL-shaped batch (64 MATH
training prompts x 8 samples, temperature 1.0, up to 8192 tokens) and time
it. Every engine runs on the same weights and the same prompts, so the
response-length drift between the two training arms does not affect the
comparison. **The headline rollout speedup comes from here.**

All of this was written on a Mac without a GPU. The CPU tests pass
(`replay/tests`, 20 tests), but **nothing in this directory has run against a
real vLLM or the SparseSpec engine yet.**

## What it needs

| Need | Where it comes from |
|---|---|
| Baseline checkpoints at steps 25 / 50 / 75 / 100 as HF weights | `baseline/run_seed.sh`, then `baseline/merge_checkpoints.sh vllm_baseline_seed0` |
| `math_l3to5_train.parquet` in `$DATA_DIR` | `baseline/prepare_data.py` (the rewards read the ground truths from it) |
| `verl-baseline` env (stock vLLM 0.9.1) | `baseline/setup_env.sh` |
| `verl-sparsespec` env with the gates passed | `HANDOFF.md`. **Do not run the sparsespec arms before the gates pass** |
| The whole A100 free | each run checks with nvidia-smi and refuses to start next to another job |

## First run on the box

Run every step from the repo root.

1. Check out the branch and check the inputs. You need the checkpoints (steps
   that are missing are skipped, not failed) and the training parquet:

   ```bash
   git fetch origin && git checkout replay-harness
   ls ~/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/
   ls ~/data/sparsespec_baseline/math_l3to5_train.parquet
   ```

   If `hf/` is empty, the checkpoints still need `bash baseline/merge_checkpoints.sh vllm_baseline_seed0`.

2. Run a smoke test on stock vLLM (about 5 minutes; it does not need the gates).
   It must end with `[replay] complete`:

   ```bash
   conda run --no-capture-output -n verl-baseline env PYTHONPATH=. python -m replay.rollout \
       --ckpt Qwen/Qwen3-0.6B --step 0 --arm vllm --tag smoke --num-prompts 4 --n 2 --max-new-tokens 512
   ```

3. Run the vLLM half of the headline in tmux. It does not need the gates, but
   it needs the whole GPU, so it cannot run next to the SparseSpec training run:

   ```bash
   HEADLINE_ARMS="vllm vllm_graph vllm_ngram" EXPERIMENTS=headline bash replay/run_replay.sh
   ```

4. **Only after Dylan confirms the gates passed**, run the same smoke test on
   SparseSpec, then everything else. Finished runs are skipped:

   ```bash
   unset INSTALL_PREFIX PREFIX; export CUDA_HOME=...     # the line from the SparseSpec env build (HANDOFF.md)
   conda run --no-capture-output -n verl-sparsespec env PYTHONPATH=. python -m replay.rollout \
       --ckpt Qwen/Qwen3-0.6B --step 0 --arm sparsespec --tag smoke --num-prompts 4 --n 2 --max-new-tokens 512
   SPARSESPEC_ADMISSION=<mode Dylan picked> bash replay/run_replay.sh
   ```

5. Send back `replay/logs/` if anything fails, and `replay/results/` when the
   runs are done. Do not fix or retry a failed run by hand.

The first headline batch's `gen_s` in the log tells you how long the plan will
take. If that is too long, cut the plan as shown below (fewer `STEPS`,
`HEADLINE_BATCHES=2`).

## Running it

```bash
tmux new -s replay
unset INSTALL_PREFIX PREFIX; export CUDA_HOME=...     # the line from the SparseSpec env build (HANDOFF.md)
DRY_RUN=1 bash replay/run_replay.sh                   # prints the 35 runs and the env of each; runs nothing
SPARSESPEC_ADMISSION=<mode of the real run> bash replay/run_replay.sh
```

Use the admission mode that the real SparseSpec training run uses (STATUS.md,
"Concurrency"), so that replay measures the same engine.

`run_replay.sh` is safe to rerun. A complete run is skipped, and a run that
crashed resumes after its last finished batch. To run part of the plan:

```bash
EXPERIMENTS=headline STEPS="25 100" bash replay/run_replay.sh
EXPERIMENTS="sampling ablation" SWEEP_STEP=50 bash replay/run_replay.sh
```

To run a single replay by hand, from the repo root in the right env:

```bash
PYTHONPATH=. python -m replay.rollout --ckpt ~/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_100 \
    --step 100 --arm sparsespec --tag adhoc --num-batches 1
```

Then run the analysis (anywhere with numpy, scipy and matplotlib):

```bash
PYTHONPATH=. python -m replay.analyze          # writes replay/results/summary.md, summary.json, figures/
```

## The experiments

| `EXPERIMENTS` | Arms | Configs | Runs | Answers |
|---|---|---|---|---|
| `headline` | vllm, vllm_graph, vllm_ngram, sparsespec | every step of `STEPS`, 4 batches each | 20 | Headline speedup; whether SparseSpec beats n-gram speculation throughout training; the distribution check (2048 samples per arm and checkpoint) |
| `length` | vllm, sparsespec | max length 4096 / 8192 on `SWEEP_STEP` | 4 | Whether the speedup grows with response length |
| `sampling` | sparsespec (vllm at each T) | T 0.65 / 1.0 x k 4 / 8 / 12 | 8 | How much T = 1.0 lowers acceptance, and which k is best for RL |
| `ablation` | vllm, sparsespec, sparsespec_streaming | PillarAttn vs fixed window at 5% | 3 | Whether content-aware token selection matters |

The arms are as follows:

- `vllm` is stock vLLM configured exactly as verl runs it for the baseline arm, which is eager.
- `vllm_graph` is the same with CUDA graphs. The baseline trains eager while SparseSpec keeps graphs, so the gap between `vllm` and `vllm_graph` shows how much of the speedup comes from graphs.
- `vllm_ngram` is vLLM's n-gram speculation with upstream's settings (k = 5).
- `sparsespec_streaming` is the same engine with a StreamingLLM-style draft: the first 4 tokens plus the most recent ones, at the same 5% budget.

The fixed-window ablation reuses upstream's `StreamingCachePtr`. `serve/rl/engine.py` now accepts `kv_cache="streaming"` and gives it the same memory plan as PillarAttn, so both caches get the same KV pool and the same concurrency. Before the ablation, `run_replay.sh` runs the GPU engine tests with `SPARSESPEC_TEST_KV_CACHE=streaming` and skips the ablation if they fail.

## How things are measured

- **Speedup:** total vLLM (eager) generation time divided by the arm's total, over the batches both runs generated from identical prompts (matched by hash). `gen_s` runs from submitting a batch to its last response. It excludes engine start-up, weight loading, a short untimed warm-up and reward grading.
- **Long tail:** `t100 - t90`, where `t_q` is when a fraction q of the 512 sequences had finished. The finish times come from vLLM's step loop and from the SparseSpec scheduler (`SparseSpecEngine.last_timeline`).
- **Acceptance length:** tokens emitted per verify cycle, `accepted + 1`. For SparseSpec it comes from the engine's statistics. For n-gram it comes from vLLM's spec-decode counters (`LLM.get_metrics`) when that vLLM version has them.
- **Distribution check:** each arm is compared with vLLM on the same prompts.
  - Reward: a two-proportion z test, Fisher's exact test, and a paired t test on per-prompt mean reward. The paired test is the better-powered one, because the 8 samples of a prompt are correlated.
  - Response length: a KS test on all lengths and on EOS-terminated lengths, and a test on the truncation rate.
  - The verdict uses a Bonferroni correction over all comparisons.
  - `vllm_graph` against `vllm` is the control. Both are stock vLLM, so any rejection there is a false positive and calibrates the others.

## Files

| Path | What |
|---|---|
| `rollout.py` | One run (checkpoint x arm x config) -> `replay/results/<experiment>/<run>.json` |
| `metrics.py` | Long-tail metrics, unfinished-sequence curves, the statistical tests |
| `analyze.py` | Pairs runs with their vLLM baseline; tables, verdict, figures |
| `run_replay.sh` | All experiments in the right conda envs, then the analysis |
| `tests/test_replay_cpu.py` | CPU tests: a reference-engine end-to-end run, the vLLM loop against a stand-in, the statistics, the analysis on synthetic results, and the shell script in dry-run mode |

Results and logs (`replay/results/`, `replay/logs/`) are git-ignored.

## Known limits

- **SparseSpec runs awake for the whole replay.** In training it sleeps and wakes every step, and re-captures its CUDA graphs on each wake. That cost is part of `timing_s/gen` in the training run but not of `gen_s` here. The end-to-end training comparison is where it shows up.
- **The n-gram acceptance length depends on vLLM 0.9.1 exposing `LLM.get_metrics()`.** If it does not, the column is empty and only the timing is reported.
- **Untested against real engines.** The vLLM driver loop (`run_engine_loop`) and the spec-decode counters were written from the vLLM 0.9.1 sources and tested only against a stand-in. The first `headline` run on the box is the real test.
