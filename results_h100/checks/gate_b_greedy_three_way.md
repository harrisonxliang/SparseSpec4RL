# Gate 3b - three-way greedy: sparsespec vs HF, vLLM vs HF, sparsespec vs vLLM

**Verdict: PASS** (R2 rule: `significance`, alpha 0.05; --tie-margin 1.0)

- model: `/workspace/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca` (HF reference: `/workspace/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`, bfloat16); vLLM file: `/workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates/gate_b_vllm_greedy.json` (vllm 0.9.1 V1)
- prompts: 16 (parquet:/workspace/data/sparsespec_baseline/math_l3to5_train.parquet), sha256 `6462aa46de39d985...`, max_new_tokens=256, temperature=0

## Summary

```
three-way greedy: sparsespec vs HF, vLLM vs HF, sparsespec vs vLLM; 16 prompts, T=0, 256 tokens; vLLM: vllm 0.9.1 V1
rules: R1 every divergence margin <= --tie-margin=1.0 logits; R2 --profile-rule=significance (--profile-alpha=0.05); contract: no strict-prefix pairs
pair                       identical  near-tie  MISMATCH  prefix  earliest  max margin
sparsespec vs HF                   3        13         0       0        14       0.125
vLLM vs HF                         4        12         0       0        10        0.25
sparsespec vs vLLM                 1        15         0       0        10        0.25
R2 literal: sparsespec diverges from HF on 13 prompt(s), vLLM on 12; earliest divergence 14 vs 10; per-token rate 13/2055 = 0.00633 vs 12/2046 = 0.00587 -> strict rule FAILS (D_S <= D_V and earliest_S >= earliest_V)
R2 significance: exact one-sided conditional binomial, H0 equal hazards: P(X >= 13) for X ~ Binomial(25, 0.501) = 0.5044 -> ok (--profile-alpha = 0.05)
R2 context: at the pooled hazard 0.0061/token (responses of ~256 tokens) the strict rule would fail an equally good engine with probability 0.67
R2 deciding rule: --profile-rule = significance -> R2 ok
```

## Checks

| result | check | detail |
|---|---|---|
| PASS | engine_response_contract | all responses end with their first EOS or have exactly max_new_tokens tokens; greedy log-probs are 0.0 |
| PASS | vllm_response_contract | vLLM file: responses obey the contract and every step is greedy |
| PASS | no_strict_prefix_engine_vs_hf | sparsespec vs HF: no response is a strict prefix of the other |
| PASS | no_strict_prefix_vllm_vs_hf | vLLM vs HF: no response is a strict prefix of the other |
| PASS | no_strict_prefix_engine_vs_vllm | sparsespec vs vLLM: no response is a strict prefix of the other |
| PASS | R1_near_ties_engine_vs_hf | sparsespec vs HF: 13 divergence(s), all near-ties (largest margin 0.125 <= 1.0); 3/16 identical |
| PASS | R1_near_ties_vllm_vs_hf | vLLM vs HF: 12 divergence(s), all near-ties (largest margin 0.25 <= 1.0); 4/16 identical |
| PASS | R1_near_ties_engine_vs_vllm | sparsespec vs vLLM: 15 divergence(s), all near-ties (largest margin 0.25 <= 1.0); 1/16 identical |
| PASS | R2_profile_significance | sparsespec vs HF no worse than vLLM vs HF (--profile-rule=significance): literal: sparsespec diverges from HF on 13 prompt(s), vLLM on 12; earliest divergence 14 vs 10; per-token rate 13/2055 = 0.00633 vs 12/2046 = 0.00587 -> strict rule FAILS (D_S <= D_V and earliest_S >= earliest_V) \| significance: exact one-sided conditional binomial, H0 equal hazards: P(X >= 13) for X ~ Binomial(25, 0.501) = 0.5044 -> ok (--profile-alpha = 0.05) |
| PASS | min_identical | 3 identical prompt(s), --min-identical=0 |

Margins: HF is the yardstick; the pair's shared prefix is teacher-forced through HF. X vs HF: HF top logit minus HF logit of X's token. sparsespec vs vLLM: the larger of the two tokens' shortfalls from HF's top logit. `vLLM margin` = vLLM's own top-1 minus top-2 logit margin at that step (from its file), when vLLM's response shares the prefix.

## sparsespec vs HF

| prompt | first diff | status | margin | sparsespec token | HF token | HF top | sparsespec shortfall | HF shortfall | vLLM margin | blame |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -1 | identical | - | - | - | - | - | - | - |  |
| 1 | 14 | near_tie | 0 | 429 | 304 | 429 | 0 | 0 | 0.125 |  |
| 2 | 15 | near_tie | 0 | 498 | 358 | 498 | 0 | 0.125 | 0.375 |  |
| 3 | 104 | near_tie | 0 | 11 | 74916 | 74916 | 0 | 0 | 0.125 |  |
| 4 | -1 | identical | - | - | - | - | - | - | - |  |
| 5 | 132 | near_tie | 0 | 24632 | 3245 | 24632 | 0 | 0 | - |  |
| 6 | 55 | near_tie | 0.125 | 279 | 432 | 432 | 0.125 | 0 | 0.125 |  |
| 7 | 149 | near_tie | 0 | 323 | 13 | 323 | 0 | 0 | - |  |
| 8 | 139 | near_tie | 0 | 8365 | 7196 | 8365 | 0 | 0.125 | 0.25 |  |
| 9 | 143 | near_tie | 0 | 369 | 311 | 369 | 0 | 0 | 0 |  |
| 10 | 145 | near_tie | 0.125 | 12564 | 1779 | 1779 | 0.125 | 0 | 0.125 |  |
| 11 | 83 | near_tie | 0 | 2877 | 4346 | 2877 | 0 | 0.125 | - |  |
| 12 | 200 | near_tie | 0.125 | 1401 | 1779 | 1779 | 0.125 | 0 | 0.125 |  |
| 13 | -1 | identical | - | - | - | - | - | - | - |  |
| 14 | 67 | near_tie | 0.125 | 11 | 1477 | 1477 | 0.125 | 0 | 0.25 |  |
| 15 | 28 | near_tie | 0 | 1156 | 807 | 1156 | 0 | 0.125 | 0 |  |

## vLLM vs HF

| prompt | first diff | status | margin | vLLM token | HF token | HF top | vLLM shortfall | HF shortfall | vLLM margin | blame |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | near_tie | 0.125 | 3491 | 17047 | 17047 | 0.125 | 0 | 0 |  |
| 1 | 68 | near_tie | 0 | 26313 | 1102 | 26313 | 0 | 0.125 | 0.125 |  |
| 2 | 15 | near_tie | 0 | 498 | 358 | 498 | 0 | 0.125 | 0.375 |  |
| 3 | 113 | near_tie | 0 | 10901 | 67901 | 67901 | 0 | 0 | 0 |  |
| 4 | -1 | identical | - | - | - | - | - | - | - |  |
| 5 | 41 | near_tie | 0.25 | 264 | 279 | 279 | 0.25 | 0 | 0 |  |
| 6 | 73 | near_tie | 0 | 279 | 1052 | 1052 | 0 | 0 | 0 |  |
| 7 | 137 | near_tie | 0 | 279 | 220 | 279 | 0 | 0 | 0.125 |  |
| 8 | 139 | near_tie | 0 | 8365 | 7196 | 8365 | 0 | 0.125 | 0.25 |  |
| 9 | -1 | identical | - | - | - | - | - | - | - |  |
| 10 | -1 | identical | - | - | - | - | - | - | - |  |
| 11 | 46 | near_tie | 0 | 1744 | 1191 | 1744 | 0 | 0.125 | 0.25 |  |
| 12 | 218 | near_tie | 0 | 476 | 1119 | 1119 | 0 | 0 | 0.125 |  |
| 13 | 62 | near_tie | 0 | 49368 | 1077 | 49368 | 0 | 0 | 0.125 |  |
| 14 | 88 | near_tie | 0.125 | 5185 | 3270 | 3270 | 0.125 | 0 | 0.125 |  |
| 15 | -1 | identical | - | - | - | - | - | - | - |  |

## sparsespec vs vLLM

| prompt | first diff | status | margin | sparsespec token | vLLM token | HF top | sparsespec shortfall | vLLM shortfall | vLLM margin | blame |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | near_tie | 0.125 | 17047 | 3491 | 17047 | 0 | 0.125 | 0 |  |
| 1 | 14 | near_tie | 0 | 429 | 304 | 429 | 0 | 0 | 0.125 |  |
| 2 | 81 | near_tie | 0.25 | 1896 | 5165 | 5165 | 0.25 | 0 | 0.125 |  |
| 3 | 104 | near_tie | 0 | 11 | 74916 | 74916 | 0 | 0 | 0.125 |  |
| 4 | -1 | identical | - | - | - | - | - | - | - |  |
| 5 | 41 | near_tie | 0.25 | 279 | 264 | 279 | 0 | 0.25 | 0 |  |
| 6 | 55 | near_tie | 0.125 | 279 | 432 | 432 | 0.125 | 0 | 0.125 |  |
| 7 | 137 | near_tie | 0 | 220 | 279 | 279 | 0 | 0 | 0.125 |  |
| 8 | 185 | near_tie | 0.125 | 18 | 17 | 18 | 0 | 0.125 | 0.125 |  |
| 9 | 143 | near_tie | 0 | 369 | 311 | 369 | 0 | 0 | 0 |  |
| 10 | 145 | near_tie | 0.125 | 12564 | 1779 | 1779 | 0.125 | 0 | 0.125 |  |
| 11 | 46 | near_tie | 0.125 | 1191 | 1744 | 1744 | 0.125 | 0 | 0.25 |  |
| 12 | 200 | near_tie | 0.125 | 1401 | 1779 | 1779 | 0.125 | 0 | 0.125 |  |
| 13 | 62 | near_tie | 0 | 1077 | 49368 | 49368 | 0 | 0 | 0.125 |  |
| 14 | 67 | near_tie | 0.125 | 11 | 1477 | 1477 | 0.125 | 0 | 0.25 |  |
| 15 | 28 | near_tie | 0.125 | 1156 | 807 | 1156 | 0 | 0.125 | 0 |  |

## HF yardstick

Yardstick (not part of the verdict): HF vs HF (cached step-by-step vs one uncached forward) flips its own argmax at 35 of 4096 positions (0.85%), largest margin 0.125 logits. Engine vs HF: 13 divergence(s) in 2055 positions with a shared prefix (0.63%). A divergence between two slightly different models also tends to happen first where the margin is small, so a divergence RATE far above HF's own, or margins far above the HF-vs-HF ones, deserve a look even when every margin is under the limit.

## Engine statistics

| stat | value |
|---|---|
| num_requests | 16 |
| num_tokens | 4096 |
| num_cycles | 514 |
| draft_tokens | 4096 |
| accepted_draft_tokens | 3626 |
| accept_len_mean | 8.054 |
| accept_rate | 0.8853 |
| num_iters | 349 |
| batch_size_mean | 13.26 |
| num_offloads | 0 |
| kv_util_peak | 0.02161 |
| host_util_peak | 0 |
| inflight_cap | 64 |
| inflight_peak | 16 |
| peak_mem_gb | 32.32 |
| process_peak_alloc_gb | 31.95 |
| process_peak_reserved_gb | 32.77 |
| gen_s | 1.853 |
