# Numbers behind the figures

## Replay headline (mean per batch)

| step | arm | gen s | vs eager | vs graphs | tok/s | long tail s | reward | truncated | accepted drafts/cycle (no bonus) | batches | logprobs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | vLLM (eager) | 467.8 | 1.00× | 0.93× | 5146 | 54.9 | 0.548 | 0.301 | - | 2 | on |
| 25 | vLLM + CUDA graphs | 435.7 | 1.07× | 1.00× | 5488 | 44.0 | 0.556 | 0.300 | - | 2 | on |
| 25 | vLLM n-gram spec. | 348.2 | 1.34× | 1.25× | 6818 | 36.3 | 0.519 | 0.293 | 0.67 | 2 | off |
| 25 | SparseSpec (async) | 313.7 | 1.49× | 1.39× | 7542 | 37.8 | 0.556 | 0.286 | 5.48 | 2 | on |
| 100 | vLLM (eager) | 422.6 | 1.00× | 0.95× | 5165 | 54.3 | 0.597 | 0.245 | - | 2 | on |
| 100 | vLLM + CUDA graphs | 401.2 | 1.05× | 1.00× | 5572 | 46.4 | 0.592 | 0.243 | - | 2 | on |
| 100 | vLLM n-gram spec. | 319.9 | 1.32× | 1.25× | 6884 | 41.4 | 0.576 | 0.241 | 0.68 | 2 | off |
| 100 | SparseSpec (async) | 286.8 | 1.47× | 1.40× | 7818 | 34.3 | 0.581 | 0.238 | 5.51 | 2 | on |

## Training, 10-step means (vLLM / SparseSpec)

| steps | reward vLLM | reward SS | len vLLM | len SS | trunc vLLM | trunc SS | gen s vLLM | gen s SS | step s vLLM | step s SS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-10 | 0.542 | 0.551 | 4980 | 5025 | 0.332 | 0.344 | 518 | 386 | 669 | 543 |
| 11-20 | 0.563 | 0.557 | 4742 | 4878 | 0.293 | 0.315 | 478 | 358 | 622 | 508 |
| 21-30 | 0.546 | 0.546 | 4819 | 4968 | 0.299 | 0.320 | 487 | 395 | 635 | 550 |
| 31-40 | 0.591 | 0.578 | 4412 | 4644 | 0.248 | 0.273 | 439 | 331 | 572 | 472 |
| 41-50 | 0.581 | 0.577 | 4550 | 4756 | 0.258 | 0.294 | 453 | 338 | 594 | 485 |
| 51-60 | 0.607 | 0.619 | 4311 | 4461 | 0.232 | 0.253 | 418 | 317 | 547 | 453 |
| 61-70 | 0.562 | 0.570 | 4588 | 4734 | 0.254 | 0.277 | 453 | 345 | 591 | 489 |
| 71-80 | 0.606 | 0.610 | 4411 | 4484 | 0.237 | 0.244 | 424 | 318 | 560 | 455 |
| 81-90 | 0.592 | 0.605 | 4338 | 4369 | 0.231 | 0.232 | 425 | 305 | 557 | 437 |
| 91-100 | 0.608 | 0.605 | 4323 | 4342 | 0.230 | 0.226 | 425 | 299 | 558 | 432 |

## Mean seconds per training step

| arm | generation | old log-prob | reference log-prob | actor update | other | total |
|---|---|---|---|---|---|---|
| SparseSpec (async) | 339.1 | 24.2 | 23.9 | 93.6 | 1.6 | 482.4 |
| vLLM (eager) | 452.0 | 23.5 | 22.8 | 90.4 | 1.8 | 590.5 |

## MATH-500 pass@1 (95% CI over problems)

| arm | step | pass@1 | CI |
|---|---|---|---|
| SparseSpec (async) | 0 | 0.6370 | ±0.0363 |
| vLLM (eager) | 0 | 0.6420 | ±0.0358 |
| SparseSpec (async) | 25 | 0.6445 | ±0.0361 |
| vLLM (eager) | 25 | 0.6665 | ±0.0349 |
| SparseSpec (async) | 50 | 0.6505 | ±0.0354 |
| vLLM (eager) | 50 | 0.6635 | ±0.0358 |
| SparseSpec (async) | 75 | 0.6665 | ±0.0354 |
| vLLM (eager) | 75 | 0.6620 | ±0.0357 |
| SparseSpec (async) | 100 | 0.6790 | ±0.0347 |
| vLLM (eager) | 100 | 0.6635 | ±0.0353 |

## Step 1 of each training attempt

| attempt | gen s | accepted drafts of 8 (no bonus) | mean len | rollout_probs_diff_mean |
|---|---|---|---|---|
| vLLM (eager) baseline | 568.4 | - | 5365 | nan |
| SparseSpec sync wrapper | 666.5 | 5.32 | 5499 | 0.00545 |
| SparseSpec async 1 CUDA queue | 1348.7 | 2.00 | 5519 | 0.00547 |
| SparseSpec async (final) | 387.0 | 5.34 | 5394 | 0.00543 |

## SparseSpec engine health over training

| metric | mean | min | max |
|---|---|---|---|
| accepted drafts of 8 (bonus not counted; paper: 6.16) | 5.427 | 5.257 | 5.557 |
| rollout_probs_diff_mean (|Δ probability|, not log-prob) | 0.00532 | 0.00513 | 0.00558 |

## Per-token generation speedup across training (vLLM / SparseSpec)

| steps | mean speedup | min | max |
|---|---|---|---|
| 1-10 | 1.359 | 1.163 | 1.477 |
| 11-20 | 1.373 | 1.261 | 1.434 |
| 21-30 | 1.285 | 1.038 | 1.422 |
| 31-40 | 1.398 | 1.302 | 1.512 |
| 41-50 | 1.400 | 1.333 | 1.462 |
| 51-60 | 1.361 | 1.324 | 1.401 |
| 61-70 | 1.356 | 1.291 | 1.454 |
| 71-80 | 1.356 | 1.280 | 1.421 |
| 81-90 | 1.403 | 1.327 | 1.461 |
| 91-100 | 1.430 | 1.331 | 1.482 |
| all | 1.372 | 1.038 | 1.512 |

## Bytes read per forward pass (estimate)

| scenario | weights GB | KV GB | KV share |
|---|---|---|---|
| decode step, KV pool full (bulk of the rollout) | 1.19 | 30.93 | 96% |
| decode step, long tail (~10 sequences × ~8.5K tokens left) | 1.19 | 9.75 | 89% |
| SparseSpec draft step, pool full (reads 5% of the KV cache) | 1.19 | 1.55 | 56% |

## One GRPO step, vLLM baseline (fig 11)

| part | seconds | source |
|---|---|---|
| rollout (one batch) | 449.9 | replay, step-25 checkpoint, batch 0 |
| slowest 10% of sequences | 54.7 | same batch: gen_s minus 90th-percentile finish |
| log-probs | 46.3 | vLLM arm, mean of 100 training steps |
| actor update | 90.4 | vLLM arm, mean of 100 training steps |
| rollout share of the step | 76.7% | composite |

## vLLM arm: mean training step (fig 12)

| part | seconds | share |
|---|---|---|
| generation (rollout) | 452.0 | 76.5% |
| actor update | 90.4 | 15.3% |
| log-probs + other | 48.1 | 8.2% |
| total step | 590.5 | 100% |

## End-to-end training time

| arm | hours (sum of step times) | mean s/step |
|---|---|---|
| vLLM (eager) arm | 16.40 | 590.5 |
| SparseSpec arm | 13.40 | 482.4 |

