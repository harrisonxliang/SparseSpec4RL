"""Rollout replay experiments (proposal section 3.3, Table 1).

A training step's rollout depends only on the policy weights, so it can be
reproduced offline: load a saved checkpoint, generate one RL-shaped batch
(64 prompts x 8 samples from the training distribution) and time it. Every
engine runs on the same weights and the same prompts, which removes the
response-length drift between the two training arms.

Run on the A100 box, from the repo root, AFTER the gates passed:

    bash replay/run_replay.sh                         every experiment on every checkpoint, then the analysis
    python -m replay.rollout --ckpt ... --arm ...     one replay run (one checkpoint, one engine, one config)
    python -m replay.analyze                          tables, statistical tests and figures from the results
    python -m pytest replay/tests -q                  CPU tests of all of the above (no GPU, no vllm)

What is in here:

* ``rollout``   one run: prompts exactly as verl builds them, generation with
                stock vLLM (eager, CUDA graphs, n-gram speculation) or the
                SparseSpec engine (PillarAttn or the fixed-window ablation),
                per-sequence finish times, rewards graded like training.
* ``metrics``   long-tail time, unfinished-sequence curves, the statistical
                tests of the distribution check (pure numpy / scipy).
* ``analyze``   pairs every run with the stock-vLLM run on the same prompts
                and writes ``replay/results/summary.md`` + figures.

Experiments (``replay/run_replay.sh``, ``EXPERIMENTS``):

    headline   vllm, vllm_graph, vllm_ngram, sparsespec; every checkpoint; 4 batches each
               (the headline speedup, the speculative baseline and the distribution check)
    length     max response length 4K vs 8K; vllm, sparsespec
    sampling   temperature {0.65, 1.0} x k {4, 8, 12}; sparsespec, plus vllm at each temperature
    ablation   PillarAttn vs fixed window (sinks + recent), both at 5% of the KV cache; plus vllm

Nothing here imports ``serve.rl.engine`` or vllm at module level: the
SparseSpec engine is imported for the sparsespec arms only, vllm for the
vllm arms only, so one module serves both conda envs and the CPU tests.
"""
