"""Per-run metrics and the statistical tests of the replay experiments.

Pure Python / numpy (scipy for the test distributions, imported where it is
used), so the CPU tests and the analysis run without torch or a GPU.

Long tail
    ``tail_metrics(finish_s)``: with N sequences finishing at the sorted times
    f_1 <= ... <= f_N (seconds since generation started), the q-quantile time
    is ``t_q = f_ceil(q N)``, the time by which a fraction q of the sequences
    had finished. The proposal's long-tail time is ``t_100 - t_90``. The same
    definition is applied to every engine, from per-sequence finish times only.

Distribution check (is SparseSpec lossless under RL sampling?)
    Speculative sampling preserves the output DISTRIBUTION, not individual
    samples, so the arms are compared as samples of two distributions:

    * reward (0/1): ``two_proportion_test`` (pooled z, two-sided) and Fisher's
      exact test on the pooled counts; ``paired_prompt_test`` compares per-prompt
      mean rewards across arms (both arms ran the same prompts), which is the
      better-powered test because the 8 samples of one prompt are correlated;
    * response length: two-sample KS test on all lengths and on the lengths of
      the responses that ended with an EOS, plus the truncation rate (responses
      cut at the length limit pile up at one value, which a KS test handles badly)
      as a two-proportion test.

    p-values are reported raw; with several checkpoints the analysis also gives
    a Bonferroni-adjusted verdict.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


# ----------------------------------------------------------------------------
# timelines
# ----------------------------------------------------------------------------
def quantile_time(sorted_finish_s: Sequence[float], q: float) -> float:
    """Time by which a fraction ``q`` of the sequences had finished (``f_ceil(q N)``)."""
    n = len(sorted_finish_s)
    if n == 0:
        raise ValueError("no finish times")
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")
    # round first: 0.9 * 10 is 9.000000000000002 in floating point
    index = max(1, math.ceil(round(q * n, 9))) - 1
    return float(sorted_finish_s[index])


def tail_metrics(finish_s: Sequence[float]) -> dict:
    """t50 / t90 / t100 and the long-tail time ``t100 - t90`` (seconds), see the module docstring."""
    if not finish_s:
        raise ValueError("no finish times")
    if any((not math.isfinite(t)) or t < 0 for t in finish_s):
        raise ValueError("finish times must be finite and >= 0")
    ordered = sorted(float(t) for t in finish_s)
    t50, t90, t100 = (quantile_time(ordered, q) for q in (0.5, 0.9, 1.0))
    return {
        "t50_s": t50,
        "t90_s": t90,
        "t100_s": t100,
        "long_tail_s": t100 - t90,
        "long_tail_frac": (t100 - t90) / t100 if t100 > 0 else 0.0,
    }


def downsample(points: Sequence, max_points: int) -> list:
    """At most ``max_points`` entries of ``points``, evenly spaced, first and last always kept."""
    if max_points < 2:
        raise ValueError("max_points must be >= 2")
    points = list(points)
    if len(points) <= max_points:
        return points
    picks = np.linspace(0, len(points) - 1, max_points).round().astype(int)
    return [points[i] for i in sorted(set(int(i) for i in picks))]


def unfinished_curve(finish_s: Sequence[float], max_points: int = 400) -> list[tuple[float, int]]:
    """``(t, sequences not finished yet)`` right after every finish event, starting at ``(0, N)``.

    Built from finish times alone, so it means the same for every engine (vLLM
    queues everything at t = 0; SparseSpec admits later, but an admitted-later
    sequence is still unfinished)."""
    ordered = sorted(float(t) for t in finish_s)
    n = len(ordered)
    curve = [(0.0, n)] + [(t, n - i - 1) for i, t in enumerate(ordered)]
    return downsample(curve, max_points)


# ----------------------------------------------------------------------------
# distribution check
# ----------------------------------------------------------------------------
def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Pooled two-proportion z test of p1 == p2 (two-sided), with a Wald 95% CI of p1 - p2."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError("both samples need at least one observation")
    if not (0 <= k1 <= n1 and 0 <= k2 <= n2):
        raise ValueError("counts must be within [0, n]")
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se_pooled = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    if se_pooled == 0.0:
        z, p = 0.0, 1.0  # both samples all 0 or all 1: no evidence of a difference
    else:
        z = (p1 - p2) / se_pooled
        p = _normal_two_sided_p(z)
    se = math.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
    return {"p1": p1, "p2": p2, "diff": p1 - p2, "ci95": [p1 - p2 - 1.96 * se, p1 - p2 + 1.96 * se], "z": z, "p": p}


def fisher_exact_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact test on the 2x2 table [[k1, n1 - k1], [k2, n2 - k2]]."""
    from scipy.stats import fisher_exact

    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")[1])


def paired_prompt_test(a: Mapping[str, Sequence[float]], b: Mapping[str, Sequence[float]]) -> dict:
    """Paired t test on per-prompt mean rewards over the prompts both arms ran.

    ``a`` / ``b`` map a prompt key to that prompt's rewards (one per sample)."""
    from scipy.stats import t as t_dist

    keys = sorted(set(a) & set(b))
    if not keys:
        return {"num_prompts": 0, "mean_diff": None, "t": None, "p": None}
    diffs = np.array([np.mean(a[k]) - np.mean(b[k]) for k in keys], dtype=np.float64)
    m = len(diffs)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if m > 1 else 0.0
    if m < 2 or sd == 0.0:
        # every prompt moved by the same amount (usually 0): a t statistic is undefined
        return {"num_prompts": m, "mean_diff": mean, "t": None, "p": 1.0 if mean == 0.0 else 0.0}
    t = mean / (sd / math.sqrt(m))
    return {"num_prompts": m, "mean_diff": mean, "t": t, "p": float(2.0 * t_dist.sf(abs(t), df=m - 1))}


def ks_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sample Kolmogorov-Smirnov test (two-sided); ``None`` fields when a sample is empty."""
    if len(a) == 0 or len(b) == 0:
        return {"statistic": None, "p": None, "n1": len(a), "n2": len(b)}
    from scipy.stats import ks_2samp

    result = ks_2samp(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return {"statistic": float(result.statistic), "p": float(result.pvalue), "n1": len(a), "n2": len(b)}


def distribution_check(samples_a: Sequence[dict], samples_b: Sequence[dict]) -> dict:
    """Every test of the module docstring for two lists of sample records.

    A sample record has ``prompt_key``, ``reward`` (0/1), ``response_len`` and
    ``finish_reason`` ("stop" / "length"), as ``replay.rollout`` writes them."""
    if not samples_a or not samples_b:
        raise ValueError("both arms need samples")

    def by_prompt(samples):
        out: dict[str, list[float]] = {}
        for s in samples:
            out.setdefault(str(s["prompt_key"]), []).append(float(s["reward"]))
        return out

    def counts(samples, field, value):
        return sum(1 for s in samples if s[field] == value), len(samples)

    ka, na = sum(int(s["reward"] > 0.5) for s in samples_a), len(samples_a)
    kb, nb = sum(int(s["reward"] > 0.5) for s in samples_b), len(samples_b)
    lengths_a = [s["response_len"] for s in samples_a]
    lengths_b = [s["response_len"] for s in samples_b]
    stopped_a = [s["response_len"] for s in samples_a if s["finish_reason"] == "stop"]
    stopped_b = [s["response_len"] for s in samples_b if s["finish_reason"] == "stop"]
    ta, _ = counts(samples_a, "finish_reason", "length")
    tb, _ = counts(samples_b, "finish_reason", "length")
    return {
        "num_samples": [na, nb],
        "reward": two_proportion_test(ka, na, kb, nb),
        "reward_fisher_p": fisher_exact_p(ka, na, kb, nb),
        "reward_paired": paired_prompt_test(by_prompt(samples_a), by_prompt(samples_b)),
        "length_mean": [float(np.mean(lengths_a)), float(np.mean(lengths_b))],
        "length_ks": ks_test(lengths_a, lengths_b),
        "length_ks_stopped": ks_test(stopped_a, stopped_b),
        "truncation": two_proportion_test(ta, na, tb, nb),
    }


def check_p_values(check: dict) -> dict[str, float | None]:
    """The p-values of one ``distribution_check`` result, by test name."""
    return {
        "reward_z": check["reward"]["p"],
        "reward_fisher": check["reward_fisher_p"],
        "reward_paired": check["reward_paired"]["p"],
        "length_ks": check["length_ks"]["p"],
        "length_ks_stopped": check["length_ks_stopped"]["p"],
        "truncation": check["truncation"]["p"],
    }
