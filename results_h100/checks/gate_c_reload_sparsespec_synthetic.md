# Gate 3c - weight reload: sparsespec engine

**Verdict: PASS**

- base model: `/workspace/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`
- checkpoint: `/workspace/ckpts/sparsespec_baseline/synthetic/relnoise0.02_seed0` (synthetic (created))
- sampling: 64 prompts x n=4 = 256 responses per sample, T=1.0, max_new_tokens=2048 (parquet:/workspace/data/sparsespec_baseline/math_l3to5_train.parquet)
- trainer forward: HF bfloat16, autocast bf16 on CUDA, logits / T, float32 log-softmax (`common.hf_trainer_logprobs`), device cuda:0
- engine sleeps while the trainer forward runs: True

## Checks

| result | check | detail |
|---|---|---|
| PASS | checkpoint_differs_from_base | 686,959,661 of 751,632,384 bf16 weights differ (91.40%) |
| PASS | build_matches_base | 227 tensors, 0 mismatched |
| PASS | reload1_bitwise | verify_weights(checkpoint): 227 tensors, 751,632,384 elements, 0 mismatched  |
| PASS | reload1_tied | tied_ok=True, shared storage=True |
| PASS | reload1_pointers_unchanged | 227 parameter pointers |
| PASS | reload1_base_no_longer_matches | verify_weights(base) reports 227 mismatched tensors (must be > 0) |
| PASS | sample_1_response_contract | 256 responses, 489462 tokens, 92.6s |
| PASS | reload2_bitwise_base | verify_weights(base): 0 mismatched of 227, tied_ok=True |
| PASS | reload2_checkpoint_no_longer_matches | verify_weights(checkpoint) reports 227 mismatched tensors (must be > 0) |
| PASS | reload2_pointers_unchanged | 227 parameter pointers |
| PASS | base_fingerprint_after_roundtrip | greedy tokens with base weights before / after the round trip: identical |
| PASS | sample_2_response_contract | 256 responses, 489184 tokens, 83.4s |
| PASS | reload3_bitwise | verify_weights(checkpoint): 0 mismatched of 227, tied_ok=True |
| PASS | reload3_pointers_unchanged | 227 parameter pointers |
| PASS | fingerprint_F2_equals_F1 | greedy tokens with checkpoint weights after reload 1 / reload 3: identical (F1=fd88f19da79f, F2=fd88f19da79f) |
| PASS | reloaded_all_finite | 489462 tokens compared, 0 non-finite |
| PASS | reloaded_mean_small | mean \|delta log p\| = 0.01665 (limit --max-mean-abs-dlogp=0.1); median 0.0005419, p99 0.1549, max 1.253 |
| PASS | base_after_roundtrip_all_finite | 489184 tokens compared, 0 non-finite |
| PASS | base_after_roundtrip_mean_small | mean \|delta log p\| = 0.01565 (limit --max-mean-abs-dlogp=0.1); median 0.0003684, p99 0.1507, max 5.469 |
| PASS | base_after_roundtrip_same_range | reloaded mean 0.01665 vs base_after_roundtrip mean 0.01565: ratio 1.064 (limit --same-range-factor=2.0, noise floor 0.0001) |
| PASS | tracking_follows_checkpoint_after_reload1 | tracking coefficient 0.9963 +/- 0.0001124 (1 = the engine's log-probs follow the checkpoint, 0 = the base model; must be > 0.5) |
| PASS | tracking_follows_base_after_reload2 | tracking coefficient 0.001752 +/- 0.000115 (must be < 0.5) |
| PASS | negative_control_clearly_larger | engine(base) vs HF(checkpoint) mean 0.187 must exceed --neg-control-factor=3.0 x max(reloaded mean 0.01665, noise floor 0.0001) = 0.04996; for scale, HF(base) vs HF(checkpoint) on the same sequences: mean 0.1867, bf16 weights changed 91.40% |

Thresholds: `--max-mean-abs-dlogp 0.1` (reloaded / base_after_roundtrip mean), `--same-range-factor 2.0` (the two means within this factor of each other, means below `--noise-floor 0.0001` count as equal), `--neg-control-factor 3.0` (negative-control mean > factor x max(reloaded mean, noise floor)), `--neg-control mean`, `--tracking-max-se 0.1` (tracking coefficient > 0.5 after reload 1 and < 0.5 after reload 2 when its standard error is at most this).

## Engine vs trainer: |delta log p| per response token

| \|delta log p\| of | count | mean | median | p99 | max | max_prob_ratio |
|---|---|---|---|---|---|---|
| reloaded: engine(checkpoint) vs HF(checkpoint) | 489462 | 0.01665 | 0.0005419 | 0.1549 | 1.253 | 3.501 |
| base_after_roundtrip: engine(base) vs HF(base) | 489184 | 0.01565 | 0.0003684 | 0.1507 | 5.469 | 237.2 |
| negative_control: engine(base) vs HF(checkpoint) | 489184 | 0.187 | 0.01168 | 2.058 | 14.38 | 1.767e+06 |
| negative_control_mirror: engine(checkpoint) vs HF(base) | 489462 | 0.1945 | 0.01546 | 2.087 | 16.13 | 1.008e+07 |
| checkpoint distance: HF(base) vs HF(checkpoint), sequences of sample 2 | 489184 | 0.1867 | 0.01175 | 2.057 | 14.37 | 1.742e+06 |

`max_prob_ratio` = exp(max |delta log p|), the worst per-token probability ratio.

## How different is the checkpoint from the base model?

- bf16 weights that differ: 686,959,661 of 751,632,384 (91.40%), in 311 of 311 tensors
- mean |delta log p| between HF(base) and HF(checkpoint) on the same sequences: 0.1867 (this is what the negative control can show at most, up to engine noise)
- tracking coefficient (0 = engine follows the base model, 1 = follows the checkpoint): after reload 1: 0.9963 +/- 0.0001124; after reload 2 (base): 0.001752 +/- 0.000115
- mean-based negative control (part of the verdict): holds. engine(base) vs HF(checkpoint) mean 0.187 must exceed --neg-control-factor=3.0 x max(reloaded mean 0.01665, noise floor 0.0001) = 0.04996; for scale, HF(base) vs HF(checkpoint) on the same sequences: mean 0.1867, bf16 weights changed 91.40%

## Greedy fingerprints

| fingerprint | weights | sha256 |
|---|---|---|
| F0 | base (as built) | 3c5b8491ba4a16f5b91a67e05a184e4f51a0f9e68a749ae09aff794ccadacd3f |
| F1 | checkpoint (reload 1, awake) | fd88f19da79fd873551d9e3aa846117beedef7d1f59e3f8f9625adbaaf93bd9a |
| F0_roundtrip | base (reload 2) | 3c5b8491ba4a16f5b91a67e05a184e4f51a0f9e68a749ae09aff794ccadacd3f |
| F2 | checkpoint (reload 3) | fd88f19da79fd873551d9e3aa846117beedef7d1f59e3f8f9625adbaaf93bd9a |

## Sampling

| sample | weights | responses | tokens | seconds | tok/s | accept_len_mean | accept_rate | num_offloads | peak_mem_gb |
|---|---|---|---|---|---|---|---|---|---|
| sample_1 | checkpoint | 256 | 489462 | 92.59 | 5286 | 6.609 | 0.7015 | 0 | 33.04 |
| sample_2 | base (after round trip) | 256 | 489184 | 83.43 | 5863 | 6.756 | 0.7198 | 0 | 33.07 |
