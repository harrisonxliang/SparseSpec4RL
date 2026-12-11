# results_h100: the run the report uses

Outputs of the experiment on one H100 80GB (RunPod, 2026-11-28 to 11-30), small enough to keep in git.
`STAGES=figures bash run_all.sh` redraws every figure and `figures/numbers.md` from these files, byte for
byte. Checkpoints, full console logs and profiler traces are not included (hundreds of MB).

| Path | What |
|---|---|
| `results/<exp>.timing.csv` | per-step training metrics of both arms (`vllm_baseline_seed0`, `sparsespec_async_seed0`): phase times, reward, lengths, and the SparseSpec engine's `sparsespec/*` counters |
| `results/<exp>.step<N>.math500.jsonl`, `math500_summary.jsonl` | MATH-500 pass@1 per problem (4 samples) and per checkpoint |
| `results/runs.jsonl`, `gpu_info.txt`, `env_verl-baseline.txt` | run metadata, GPU and software versions |
| `logs/*.log` | per-step metric lines of the training logs. `sparsespec_seed0` (synchronous engine) and `sparsespec_async_seed0.attempt0_maxconn1` (async with one CUDA queue) are the step-1 diagnostic runs behind `fig7` |
| `replay/results/headline/*.json` | rollout replay: steps 25 and 100, 2 batches of 64 prompts × 8 samples, four engines on the same prompts |
| `replay/results/summary.md`, `summary.json` | replay speedups and the distribution tests |
| `figures/`, `figures_poster/` | report and poster figures; `numbers.md` has every number behind them |
| `checks/` | correctness checks: greedy three-way comparison (SparseSpec / HF / stock vLLM), weight reload, sampler review; `async/` repeats the greedy check with async scheduling |
| `profile/` | nsys and py-spy summaries of the synchronous engine (GPU idle 45.5%), which motivated async scheduling |

The vLLM n-gram replay arm ran without log-probs: vLLM 0.9.1 turns speculation off for requests that
ask for them. `replay/run_replay.sh` now does this automatically.
