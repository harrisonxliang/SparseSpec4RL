# Gate 3c reference - stock vLLM vs the HF trainer forward

- checkpoint: `/workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_50`
- vLLM 0.9.1, dtype bfloat16, T=1.0, top_p=1, top_k=-1, max_tokens=2048
- 64 prompts x n=4 = 256 sequences, 482723 response tokens (parquet:/workspace/data/sparsespec_baseline/math_l3to5_train.parquet)

| \|delta log p\| of | count | mean | median | p99 | max | max_prob_ratio |
|---|---|---|---|---|---|---|
| stock vLLM (sampled-token log-prob) vs HF trainer forward | 482723 | 0.01412 | 0.0002465 | 0.1304 | 0.679 | 1.972 |

`max_prob_ratio` = exp(max |delta log p|). Compare with the `reloaded` row of gate_c_reload.
