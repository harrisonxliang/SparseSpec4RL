# Gate 3c reference - stock vLLM vs the HF trainer forward

- checkpoint: `/workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_25`
- vLLM 0.9.1, dtype bfloat16, T=1.0, top_p=1, top_k=-1, max_tokens=2048
- 64 prompts x n=4 = 256 sequences, 481633 response tokens (parquet:/workspace/data/sparsespec_baseline/math_l3to5_train.parquet)

| \|delta log p\| of | count | mean | median | p99 | max | max_prob_ratio |
|---|---|---|---|---|---|---|
| stock vLLM (sampled-token log-prob) vs HF trainer forward | 481633 | 0.01421 | 0.0002669 | 0.13 | 0.6484 | 1.913 |

`max_prob_ratio` = exp(max |delta log p|). Compare with the `reloaded` row of gate_c_reload.
