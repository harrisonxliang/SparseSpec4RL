# Gate 3c - weight reload: sparsespec engine

**Verdict: FAIL**

## Failure class: `negative_control_underpowered` (checkpoint too close to the base model)

The gate FAILED only because the checkpoint is too close to the base model for the 3x mean rule to have power; this is consistent with a correct engine, and the default verdict (FAIL, exit status 1) is unchanged. Every engine check passed: bitwise reload, parameter pointers, tied weights, greedy fingerprints, response contract, the reloaded / base_after_roundtrip means and their same-range rule. The only failed check is negative_control_clearly_larger: it needs engine(base) vs HF(checkpoint) mean |delta log p| (0.01904) to exceed 3 x max(reloaded mean 0.01515, noise floor 0.0001) = 0.04544, but HF(base) and HF(checkpoint) themselves differ by only 0.01826 on the same sequences (3.641% of bf16 weights changed: 27,370,123 of 751,632,384). Stock vLLM on the same checkpoint differs from the same trainer forward by mean 0.01421: this engine's reloaded mean is within 2x of that, and an engine with stock vLLM's noise would need more than 3 x that = 0.04263 >= 0.01826, so it could not pass either. Tracking coefficients (0 = the engine's log-probs follow the base model, 1 = they follow the checkpoint): 0.6757 +/- 0.001148 after reload 1 (checkpoint weights) and 0.3208 +/- 0.001118 after reload 2 (base weights); their standard errors are within --tracking-max-se=0.1, so they were part of the verdict and passed (> 0.5 after reload 1, < 0.5 after reload 2): the engine follows whichever weights it holds. Rerun the gate on the step-50 checkpoint, which is further from the base model: python integration/gates/gate_c_vllm_reference.py --ckpt /workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_50 --tag step50 --out-dir /workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates ; then python -m integration.gates.gate_c_reload --engine sparsespec --ckpt /workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_50 --vllm-reference /workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates/gate_c_vllm_reference_step50.json --tag sparsespec_step50 --out-dir /workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates.

Rerun on the step-50 checkpoint (repo root, `PYTHONPATH=$PWD`):

```bash
# env: verl-baseline
python integration/gates/gate_c_vllm_reference.py --ckpt /workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_50 --tag step50 --out-dir /workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates
# env: verl-sparsespec
python -m integration.gates.gate_c_reload --engine sparsespec --ckpt /workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_50 --vllm-reference /workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates/gate_c_vllm_reference_step50.json --tag sparsespec_step50 --out-dir /workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates
```

- base model: `/workspace/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`
- checkpoint: `/workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_25` (given)
- sampling: 64 prompts x n=4 = 256 responses per sample, T=1.0, max_new_tokens=2048 (parquet:/workspace/data/sparsespec_baseline/math_l3to5_train.parquet)
- trainer forward: HF bfloat16, autocast bf16 on CUDA, logits / T, float32 log-softmax (`common.hf_trainer_logprobs`), device cuda:0
- engine sleeps while the trainer forward runs: True

## Checks

| result | check | detail |
|---|---|---|
| PASS | checkpoint_differs_from_base | 27,370,123 of 751,632,384 bf16 weights differ (3.64%) |
| PASS | build_matches_base | 227 tensors, 0 mismatched |
| PASS | reload1_bitwise | verify_weights(checkpoint): 227 tensors, 751,632,384 elements, 0 mismatched  |
| PASS | reload1_tied | tied_ok=True, shared storage=True |
| PASS | reload1_pointers_unchanged | 227 parameter pointers |
| PASS | reload1_base_no_longer_matches | verify_weights(base) reports 173 mismatched tensors (must be > 0) |
| PASS | sample_1_response_contract | 256 responses, 479220 tokens, 81.6s |
| PASS | reload2_bitwise_base | verify_weights(base): 0 mismatched of 227, tied_ok=True |
| PASS | reload2_checkpoint_no_longer_matches | verify_weights(checkpoint) reports 173 mismatched tensors (must be > 0) |
| PASS | reload2_pointers_unchanged | 227 parameter pointers |
| PASS | base_fingerprint_after_roundtrip | greedy tokens with base weights before / after the round trip: identical |
| PASS | sample_2_response_contract | 256 responses, 499013 tokens, 83.5s |
| PASS | reload3_bitwise | verify_weights(checkpoint): 0 mismatched of 227, tied_ok=True |
| PASS | reload3_pointers_unchanged | 227 parameter pointers |
| PASS | fingerprint_F2_equals_F1 | greedy tokens with checkpoint weights after reload 1 / reload 3: identical (F1=bcaef1cec513, F2=bcaef1cec513) |
| PASS | reloaded_all_finite | 479220 tokens compared, 0 non-finite |
| PASS | reloaded_mean_small | mean \|delta log p\| = 0.01515 (limit --max-mean-abs-dlogp=0.1); median 0.000289, p99 0.1481, max 0.8997 |
| PASS | base_after_roundtrip_all_finite | 499013 tokens compared, 0 non-finite |
| PASS | base_after_roundtrip_mean_small | mean \|delta log p\| = 0.01562 (limit --max-mean-abs-dlogp=0.1); median 0.0003717, p99 0.1487, max 0.9359 |
| PASS | base_after_roundtrip_same_range | reloaded mean 0.01515 vs base_after_roundtrip mean 0.01562: ratio 1.031 (limit --same-range-factor=2.0, noise floor 0.0001) |
| PASS | tracking_follows_checkpoint_after_reload1 | tracking coefficient 0.6757 +/- 0.001148 (1 = the engine's log-probs follow the checkpoint, 0 = the base model; must be > 0.5) |
| PASS | tracking_follows_base_after_reload2 | tracking coefficient 0.3208 +/- 0.001118 (must be < 0.5) |
| **FAIL** | negative_control_clearly_larger | engine(base) vs HF(checkpoint) mean 0.01904 must exceed --neg-control-factor=3.0 x max(reloaded mean 0.01515, noise floor 0.0001) = 0.04544; for scale, HF(base) vs HF(checkpoint) on the same sequences: mean 0.01826, bf16 weights changed 3.64%. The two trainer models themselves differ by no more than the required amount: this checkpoint is too close to the base model for the mean rule to be satisfiable by an engine as noisy as this one (the stock-vLLM reference on the same checkpoint shows whether a correct engine is less noisy). Use --synthetic for a decisive mean-based control, or --neg-control tracking |

Thresholds: `--max-mean-abs-dlogp 0.1` (reloaded / base_after_roundtrip mean), `--same-range-factor 2.0` (the two means within this factor of each other, means below `--noise-floor 0.0001` count as equal), `--neg-control-factor 3.0` (negative-control mean > factor x max(reloaded mean, noise floor)), `--neg-control mean`, `--tracking-max-se 0.1` (tracking coefficient > 0.5 after reload 1 and < 0.5 after reload 2 when its standard error is at most this).

## Engine vs trainer: |delta log p| per response token

| \|delta log p\| of | count | mean | median | p99 | max | max_prob_ratio |
|---|---|---|---|---|---|---|
| reloaded: engine(checkpoint) vs HF(checkpoint) | 479220 | 0.01515 | 0.000289 | 0.1481 | 0.8997 | 2.459 |
| base_after_roundtrip: engine(base) vs HF(base) | 499013 | 0.01562 | 0.0003717 | 0.1487 | 0.9359 | 2.55 |
| negative_control: engine(base) vs HF(checkpoint) | 499013 | 0.01904 | 0.0005417 | 0.1948 | 1.283 | 3.609 |
| negative_control_mirror: engine(checkpoint) vs HF(base) | 479220 | 0.01839 | 0.0004345 | 0.1938 | 1.279 | 3.593 |
| checkpoint distance: HF(base) vs HF(checkpoint), sequences of sample 2 | 499013 | 0.01826 | 0.0004869 | 0.1863 | 1.204 | 3.333 |

`max_prob_ratio` = exp(max |delta log p|), the worst per-token probability ratio.

## How different is the checkpoint from the base model?

- bf16 weights that differ: 27,370,123 of 751,632,384 (3.64%), in 257 of 311 tensors
- mean |delta log p| between HF(base) and HF(checkpoint) on the same sequences: 0.01826 (this is what the negative control can show at most, up to engine noise)
- tracking coefficient (0 = engine follows the base model, 1 = follows the checkpoint): after reload 1: 0.6757 +/- 0.001148; after reload 2 (base): 0.3208 +/- 0.001118
- mean-based negative control (part of the verdict): does NOT hold. engine(base) vs HF(checkpoint) mean 0.01904 must exceed --neg-control-factor=3.0 x max(reloaded mean 0.01515, noise floor 0.0001) = 0.04544; for scale, HF(base) vs HF(checkpoint) on the same sequences: mean 0.01826, bf16 weights changed 3.64%. The two trainer models themselves differ by no more than the required amount: this checkpoint is too close to the base model for the mean rule to be satisfiable by an engine as noisy as this one (the stock-vLLM reference on the same checkpoint shows whether a correct engine is less noisy). Use --synthetic for a decisive mean-based control, or --neg-control tracking

## Side by side with stock vLLM

Reference file: `/workspace/gate_bundles/gates_a78db6dcf7d8_20261129T170222Z/gates/gate_c_vllm_reference_step25.json` (checkpoint `/workspace/ckpts/sparsespec_baseline/vllm_baseline_seed0/hf/global_step_25`, 256 sequences)

| \|delta log p\| of | count | mean | median | p99 | max | max_prob_ratio |
|---|---|---|---|---|---|---|
| sparsespec: reloaded | 479220 | 0.01515 | 0.000289 | 0.1481 | 0.8997 | 2.459 |
| sparsespec: base_after_roundtrip | 499013 | 0.01562 | 0.0003717 | 0.1487 | 0.9359 | 2.55 |
| stock vLLM vs HF trainer | 481633 | 0.01421 | 0.0002669 | 0.13 | 0.6484 | 1.913 |

Ratio of means, sparsespec reloaded / stock vLLM: 1.066

## Greedy fingerprints

| fingerprint | weights | sha256 |
|---|---|---|
| F0 | base (as built) | 3c5b8491ba4a16f5b91a67e05a184e4f51a0f9e68a749ae09aff794ccadacd3f |
| F1 | checkpoint (reload 1, awake) | bcaef1cec5135c35125bad43b04728092eec5819269f06baaecd449ef5b0d86e |
| F0_roundtrip | base (reload 2) | 3c5b8491ba4a16f5b91a67e05a184e4f51a0f9e68a749ae09aff794ccadacd3f |
| F2 | checkpoint (reload 3) | bcaef1cec5135c35125bad43b04728092eec5819269f06baaecd449ef5b0d86e |

## Sampling

| sample | weights | responses | tokens | seconds | tok/s | accept_len_mean | accept_rate | num_offloads | peak_mem_gb |
|---|---|---|---|---|---|---|---|---|---|
| sample_1 | checkpoint | 256 | 479220 | 81.59 | 5873 | 6.804 | 0.7258 | 0 | 33.11 |
| sample_2 | base (after round trip) | 256 | 499013 | 83.49 | 5977 | 6.725 | 0.716 | 0 | 33.07 |
