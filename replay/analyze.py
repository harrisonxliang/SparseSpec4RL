"""Tables, statistical tests and figures from the replay results.

    PYTHONPATH=. python -m replay.analyze                      # reads replay/results/*/*.json
    PYTHONPATH=. python -m replay.analyze --results-dir <dir> --alpha 0.05

Writes ``<results-dir>/summary.md`` (every table below), ``summary.json``
(the same numbers) and ``<results-dir>/figures/*.png`` (matplotlib, if it is
installed). Runs anywhere with numpy + scipy; needs no GPU.

Pairing
    Every run is compared with the ``vllm`` run (stock vLLM, eager, as the
    baseline trains) of the same experiment, checkpoint, temperature, length
    limit and prompt seed. Batches are matched by the hash of their prompts,
    so only batches both runs generated from the same prompts count.
    Speedup = sum of vLLM ``gen_s`` / sum of the arm's ``gen_s`` over the
    matched batches (the ratio of total rollout time).

Tables
    all runs       one row per run (every experiment)
    headline       speedup over vLLM per checkpoint and arm, acceptance length, long-tail time
    length         speedup at each response-length limit
    sampling       acceptance length and speedup over temperature x draft length k
    ablation       PillarAttn vs fixed window
    distribution   reward / length / truncation tests of every arm against vLLM on the same
                   prompts (``replay.metrics.distribution_check``); ``vllm_graph`` against
                   ``vllm`` is the control: two stock-vLLM configurations, so a rejection
                   there measures the false-positive rate of the tests, not a bug

The verdict of the distribution check uses a Bonferroni correction over all
(arm, checkpoint, test) comparisons of the table.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from integration.gates import common  # noqa: E402
from replay import metrics  # noqa: E402
from replay.rollout import BASELINE_ARM, DEFAULT_OUT_DIR, RESULT_FORMAT, RESULT_KIND  # noqa: E402

# display order of the arms, and their colours in every figure (colour follows the arm, never its rank)
ARM_ORDER = ("vllm", "vllm_graph", "vllm_ngram", "sparsespec", "sparsespec_streaming", "reference")
ARM_COLORS = {
    "vllm": "#2a78d6",
    "sparsespec": "#eb6834",
    "vllm_ngram": "#1baf7a",
    "vllm_graph": "#eda100",
    "sparsespec_streaming": "#e87ba4",
    "reference": "#6250d6",
}
ARM_LABELS = {
    "vllm": "vLLM (eager)",
    "vllm_graph": "vLLM (CUDA graphs)",
    "vllm_ngram": "vLLM n-gram",
    "sparsespec": "SparseSpec",
    "sparsespec_streaming": "SparseSpec, fixed window",
    "reference": "HF reference",
}
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DIST_TESTS = ("reward_z", "reward_paired", "length_ks", "truncation")


# ----------------------------------------------------------------------------
# loading and pairing
# ----------------------------------------------------------------------------
def load_runs(results_dir: str) -> list[dict]:
    """Every replay result under ``results_dir`` (``<tag>/<run>.json``) with at least one batch."""
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "*.json"))):
        try:
            with open(path) as f:
                record = json.load(f)
        except (OSError, ValueError) as exc:
            common.log(f"[analyze] skipping unreadable {path}: {exc}")
            continue
        if record.get("kind") != RESULT_KIND or record.get("format") != RESULT_FORMAT:
            continue
        if not record.get("batches"):
            common.log(f"[analyze] skipping {path}: no finished batch")
            continue
        record["path"] = path
        runs.append(record)
    return runs


def pair_key(config: dict) -> tuple:
    """Runs with the same key ran the same workload; one of them should be the vLLM baseline."""
    return (
        config["tag"],
        config["step"],
        float(config["temperature"]),
        int(config["max_new_tokens"]),
        int(config["prompt_seed"]),
        int(config["num_prompts"]),
        int(config["n"]),
    )


def k_of(config: dict):
    """Draft length of the run (None for plain vLLM)."""
    if config["engine"] == "vllm":
        return config.get("ngram_tokens")
    return config.get("spec_stride")


def matched_batches(run: dict, baseline: dict) -> list[tuple[dict, dict]]:
    by_hash = {b["prompts_sha256"]: b for b in baseline["batches"]}
    return [(b, by_hash[b["prompts_sha256"]]) for b in run["batches"] if b["prompts_sha256"] in by_hash]


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize_run(run: dict, baseline: dict | None) -> dict:
    """One row of the "all runs" table."""
    config, batches = run["config"], run["batches"]
    gen = sum(b["gen_s"] for b in batches)
    tokens = sum(b["num_tokens"] for b in batches)
    row = {
        "tag": config["tag"],
        "step": config["step"],
        "arm": config["arm"],
        "temperature": config["temperature"],
        "max_new_tokens": config["max_new_tokens"],
        "k": k_of(config),
        "kv_cache": config.get("kv_cache") if config["engine"] != "vllm" else None,
        "num_batches": len(batches),
        "complete": bool(run.get("complete")),
        "ok": bool(run.get("ok", True)),
        "gen_s_mean": gen / len(batches),
        "tokens_per_s": tokens / gen if gen > 0 else None,
        "mean_response_len": tokens / sum(b["num_sequences"] for b in batches),
        "accept_len_mean": _mean(b["engine_stats"].get("accept_len_mean") for b in batches),
        "batch_size_mean": _mean(b["engine_stats"].get("batch_size_mean") for b in batches),
        "num_offloads": _mean(b["engine_stats"].get("num_offloads") for b in batches),
        "long_tail_s": _mean((b["tail"] or {}).get("long_tail_s") for b in batches),
        "long_tail_frac": _mean((b["tail"] or {}).get("long_tail_frac") for b in batches),
        "reward_mean": _mean(b["reward_mean"] for b in batches),
        "truncation_rate": _mean(b["truncation_rate"] for b in batches),
        "speedup": None,
        "speedup_min": None,
        "speedup_max": None,
        "matched_batches": 0,
        "path": run["path"],
    }
    if baseline is not None:
        pairs = matched_batches(run, baseline)
        if pairs:
            arm_s = sum(b["gen_s"] for b, _ in pairs)
            base_s = sum(v["gen_s"] for _, v in pairs)
            ratios = [v["gen_s"] / b["gen_s"] for b, v in pairs if b["gen_s"] > 0]
            row.update(
                speedup=base_s / arm_s if arm_s > 0 else None,
                speedup_min=min(ratios) if ratios else None,
                speedup_max=max(ratios) if ratios else None,
                matched_batches=len(pairs),
            )
    return row


def baselines_by_key(runs: list[dict]) -> dict:
    out = {}
    for run in runs:
        if run["config"]["arm"] == BASELINE_ARM:
            key = pair_key(run["config"])
            if key in out:
                common.log(f"[analyze] two vLLM baselines for {key}: keeping {out[key]['path']}")
                continue
            out[key] = run
    return out


def arm_rank(arm: str) -> int:
    return ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)


# ----------------------------------------------------------------------------
# distribution check
# ----------------------------------------------------------------------------
def distribution_rows(runs: list[dict], baselines: dict) -> list[dict]:
    rows = []
    for run in runs:
        config = run["config"]
        if config["arm"] == BASELINE_ARM:
            continue
        baseline = baselines.get(pair_key(config))
        if baseline is None:
            continue
        pairs = matched_batches(run, baseline)
        if not pairs:
            continue
        samples_arm = [s for b, _ in pairs for s in b["samples"]]
        samples_base = [s for _, v in pairs for s in v["samples"]]
        check = metrics.distribution_check(samples_arm, samples_base)
        rows.append(
            {
                "tag": config["tag"],
                "step": config["step"],
                "arm": config["arm"],
                "temperature": config["temperature"],
                "max_new_tokens": config["max_new_tokens"],
                "k": k_of(config),
                "check": check,
                "p": metrics.check_p_values(check),
            }
        )
    rows.sort(key=lambda r: (r["tag"], r["step"], arm_rank(r["arm"]), r["temperature"], r["max_new_tokens"]))
    return rows


def distribution_verdict(rows: list[dict], alpha: float) -> dict:
    """Bonferroni over every (row, test) p-value of DIST_TESTS that exists."""
    tested = [(r, t, r["p"][t]) for r in rows for t in DIST_TESTS if r["p"].get(t) is not None]
    if not tested:
        return {"num_tests": 0, "alpha": alpha, "threshold": None, "rejections": [], "control_rejections": []}
    threshold = alpha / len(tested)
    rejections = [
        {"tag": r["tag"], "step": r["step"], "arm": r["arm"], "T": r["temperature"], "L": r["max_new_tokens"],
         "test": t, "p": p}  # fmt: skip
        for r, t, p in tested
        if p < threshold
    ]
    return {
        "num_tests": len(tested),
        "alpha": alpha,
        "threshold": threshold,
        "rejections": [x for x in rejections if x["arm"] != "vllm_graph"],
        "control_rejections": [x for x in rejections if x["arm"] == "vllm_graph"],
    }


# ----------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------
def _x(value) -> str:
    return "-" if value is None else f"{value:.2f}x"


def _s(value) -> str:
    return "-" if value is None else f"{value:.1f}"


def _f(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _p(value) -> str:
    if value is None:
        return "-"
    return "<1e-4" if value < 1e-4 else f"{value:.3g}"


def all_runs_table(rows: list[dict]) -> str:
    headers = ["tag", "step", "arm", "T", "max len", "k", "batches", "gen s", "tok/s", "speedup",
               "accept len", "long tail s", "reward", "truncated", "ok"]  # fmt: skip
    body = [
        [r["tag"], r["step"], r["arm"], f"{r['temperature']:g}", r["max_new_tokens"], r["k"],
         f"{r['num_batches']}{'' if r['complete'] else ' (incomplete)'}", _s(r["gen_s_mean"]),
         _s(r["tokens_per_s"]), _x(r["speedup"]), _f(r["accept_len_mean"], 2), _s(r["long_tail_s"]),
         _f(r["reward_mean"]), _f(r["truncation_rate"]), "yes" if r["ok"] else "**NO**"]  # fmt: skip
        for r in rows
    ]
    return common.md_table(headers, body)


def headline_table(rows: list[dict]) -> str:
    rows = [r for r in rows if r["tag"] == "headline"]
    if not rows:
        return "_no headline runs_"
    arms = sorted({r["arm"] for r in rows}, key=arm_rank)
    steps = sorted({r["step"] for r in rows})
    by = {(r["step"], r["arm"]): r for r in rows}
    headers = ["step", "vLLM gen s"] + [f"{a} speedup" for a in arms if a != BASELINE_ARM]
    headers += ["SparseSpec accept len", "long tail s (vLLM / SparseSpec)", "batches"]
    body = []
    for step in steps:
        base = by.get((step, BASELINE_ARM))
        ss = by.get((step, "sparsespec"))
        line = [step, _s(base["gen_s_mean"]) if base else "-"]
        line += [_x(by[(step, a)]["speedup"]) if (step, a) in by else "-" for a in arms if a != BASELINE_ARM]
        line += [
            _f(ss["accept_len_mean"], 2) if ss else "-",
            f"{_s(base['long_tail_s']) if base else '-'} / {_s(ss['long_tail_s']) if ss else '-'}",
            min(r["matched_batches"] or r["num_batches"] for r in rows if r["step"] == step),
        ]
        body.append(line)
    return common.md_table(headers, body)


def simple_table(rows: list[dict], tag: str, columns: list[tuple[str, str]]) -> str:
    rows = sorted([r for r in rows if r["tag"] == tag],
                  key=lambda r: (r["step"], r["temperature"], r["max_new_tokens"], arm_rank(r["arm"]), r["k"] or 0))  # fmt: skip
    if not rows:
        return f"_no {tag} runs_"
    fmt = {"speedup": _x, "accept_len_mean": lambda v: _f(v, 2), "gen_s_mean": _s, "tokens_per_s": _s,
           "long_tail_s": _s, "reward_mean": _f, "truncation_rate": _f, "batch_size_mean": _s}  # fmt: skip
    body = [[fmt.get(key, lambda v: "-" if v is None else v)(r[key]) for key, _ in columns] for r in rows]
    return common.md_table([title for _, title in columns], body)


def distribution_table(rows: list[dict]) -> str:
    if not rows:
        return "_no arm has a vLLM run on the same prompts_"
    headers = ["tag", "step", "arm", "T", "max len", "samples", "reward arm / vLLM", "diff [95% CI]",
               "p (z)", "p (paired by prompt)", "mean len arm / vLLM", "p (KS len)", "p (KS len, EOS only)",
               "truncated arm / vLLM", "p (truncation)"]  # fmt: skip
    body = []
    for r in rows:
        c = r["check"]
        reward = c["reward"]
        body.append(
            [r["tag"], r["step"], r["arm"], f"{r['temperature']:g}", r["max_new_tokens"],
             f"{c['num_samples'][0]} / {c['num_samples'][1]}", f"{reward['p1']:.3f} / {reward['p2']:.3f}",
             f"{reward['diff']:+.3f} [{reward['ci95'][0]:+.3f}, {reward['ci95'][1]:+.3f}]", _p(reward["p"]),
             _p(c["reward_paired"]["p"]), f"{c['length_mean'][0]:.0f} / {c['length_mean'][1]:.0f}",
             _p(c["length_ks"]["p"]), _p(c["length_ks_stopped"]["p"]),
             f"{c['truncation']['p1']:.3f} / {c['truncation']['p2']:.3f}", _p(c["truncation"]["p"])]  # fmt: skip
        )
    return common.md_table(headers, body)


def verdict_text(verdict: dict) -> str:
    if verdict["num_tests"] == 0:
        return "No distribution check could be computed (no arm has a vLLM run on the same prompts)."
    lines = [
        f"{verdict['num_tests']} tests ({', '.join(DIST_TESTS)}), Bonferroni threshold "
        f"{verdict['alpha']:g} / {verdict['num_tests']} = {verdict['threshold']:.2g}."
    ]
    if verdict["rejections"]:
        lines.append("**Equality is rejected for:**")
        lines += [f"- {x['arm']} at step {x['step']} ({x['tag']}, T={x['T']:g}, L={x['L']}): {x['test']} p={_p(x['p'])}"
                  for x in verdict["rejections"]]  # fmt: skip
    else:
        lines.append("No test rejects equality with stock vLLM at the corrected threshold.")
    if verdict["control_rejections"]:
        lines.append(
            "The control (vllm_graph vs vllm, two stock-vLLM configurations) is ALSO rejected "
            f"{len(verdict['control_rejections'])} time(s): treat rejections above as no stronger than that."
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _legend_below(ax, ncol: int) -> None:
    """Legend under the plot area, so it never covers a mark."""
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=max(1, ncol))  # fmt: skip


def _label_line_ends(ax, series: list[tuple[str, list, list]]) -> None:
    """Direct labels at the right end of each line (<= 4 series), in text ink."""
    if len(series) > 4:
        return
    for arm, xs, ys in series:
        if xs:
            ax.annotate(ARM_LABELS.get(arm, arm), (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT_2)  # fmt: skip


def make_figures(rows: list[dict], runs: list[dict], out_dir: str) -> list[str]:
    """PNG figures into ``out_dir``; returns the paths written (none without matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        common.log("[analyze] matplotlib not installed: no figures")
        return []
    os.makedirs(out_dir, exist_ok=True)
    written = []

    def save(fig, name: str) -> None:
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        written.append(path)

    # 1. headline speedup over vLLM, per checkpoint
    head = [r for r in rows if r["tag"] == "headline" and r["arm"] != BASELINE_ARM and r["speedup"] is not None]
    if head:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=SURFACE)
        series = []
        for arm in sorted({r["arm"] for r in head}, key=arm_rank):
            pts = sorted((r["step"], r["speedup"]) for r in head if r["arm"] == arm)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, color=ARM_COLORS.get(arm, TEXT_2), linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=ARM_LABELS.get(arm, arm))  # fmt: skip
            series.append((arm, xs, ys))
        ax.axhline(1.0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        _label_line_ends(ax, series)
        _style(ax, "Rollout speedup over stock vLLM (eager), same checkpoint and prompts", "training step",
               "speedup (x)")  # fmt: skip
        _legend_below(ax, len(series))
        save(fig, "speedup_vs_step.png")

    # 2. unfinished sequences over time, headline, latest checkpoint, batch 0
    head_runs = [r for r in runs if r["config"]["tag"] == "headline"]
    if head_runs:
        last = max(r["config"]["step"] for r in head_runs)
        fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=SURFACE)
        plotted = 0
        for run in sorted(
            (r for r in head_runs if r["config"]["step"] == last), key=lambda r: arm_rank(r["config"]["arm"])
        ):
            curve = run["batches"][0].get("unfinished_curve")
            if not curve:
                continue
            arm = run["config"]["arm"]
            ax.step([p[0] for p in curve], [p[1] for p in curve], where="post", linewidth=2,
                    color=ARM_COLORS.get(arm, TEXT_2), label=ARM_LABELS.get(arm, arm))  # fmt: skip
            plotted += 1
        if plotted:
            _style(ax, f"Sequences still generating, step {last}, batch 0", "seconds since the batch was submitted",
                   "unfinished sequences")  # fmt: skip
            _legend_below(ax, plotted)
            save(fig, "unfinished_vs_time.png")
        else:
            plt.close(fig)

    # 3. sampling sensitivity: acceptance length and speedup over k, one line per temperature
    samp = [r for r in rows if r["tag"] == "sampling" and r["arm"] == "sparsespec"]
    if samp:
        temps = sorted({r["temperature"] for r in samp})
        temp_colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
        for metric, ylabel, name in (("accept_len_mean", "tokens per verify cycle", "sampling_accept_len.png"),
                                     ("speedup", "speedup over vLLM (x)", "sampling_speedup.png")):  # fmt: skip
            fig, ax = plt.subplots(figsize=(5.2, 3.4), facecolor=SURFACE)
            for i, temp in enumerate(temps):
                pts = sorted((r["k"], r[metric]) for r in samp if r["temperature"] == temp and r[metric] is not None)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=temp_colors[i % len(temp_colors)],
                            linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5,
                            label=f"T = {temp:g}")  # fmt: skip
            _style(ax, f"SparseSpec {ylabel.split(' (')[0]} by draft length", "draft length k", ylabel)
            _legend_below(ax, len(temps))
            save(fig, name)

    # 4. response-length limit
    length = [r for r in rows if r["tag"] == "length" and r["arm"] != BASELINE_ARM and r["speedup"] is not None]
    if length:
        fig, ax = plt.subplots(figsize=(5.2, 3.4), facecolor=SURFACE)
        limits = sorted({r["max_new_tokens"] for r in length})
        arms = sorted({r["arm"] for r in length}, key=arm_rank)
        width = min(0.35, 0.8 / max(1, len(arms)))
        for j, arm in enumerate(arms):
            vals = [next((r["speedup"] for r in length if r["arm"] == arm and r["max_new_tokens"] == L), 0.0)
                    for L in limits]  # fmt: skip
            xs = [i + (j - (len(arms) - 1) / 2) * width for i in range(len(limits))]
            ax.bar(xs, vals, width=width * 0.92, color=ARM_COLORS.get(arm, TEXT_2), label=ARM_LABELS.get(arm, arm))
            for x, v in zip(xs, vals):
                ax.annotate(f"{v:.2f}x", (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=8, color=TEXT_2)  # fmt: skip
        ax.set_xticks(range(len(limits)), [f"{L // 1024}K" if L % 1024 == 0 else str(L) for L in limits])
        ax.axhline(1.0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        _style(ax, "Speedup over vLLM by response-length limit", "max response length", "speedup (x)")
        if len(arms) > 1:
            _legend_below(ax, len(arms))
        save(fig, "length_speedup.png")
    return written


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def analyze(results_dir: str, alpha: float = 0.05, figures: bool = True) -> dict:
    runs = load_runs(results_dir)
    baselines = baselines_by_key(runs)
    rows = [summarize_run(run, baselines.get(pair_key(run["config"]))) for run in runs]
    rows.sort(
        key=lambda r: (r["tag"], r["step"], r["temperature"], r["max_new_tokens"], arm_rank(r["arm"]), r["k"] or 0)
    )
    missing = sorted({(r["tag"], r["step"]) for r in rows if r["speedup"] is None and r["arm"] != BASELINE_ARM})
    dist = distribution_rows(runs, baselines)
    verdict = distribution_verdict(dist, alpha)
    figure_paths = make_figures(rows, runs, os.path.join(results_dir, "figures")) if figures else []

    sections = [
        "# Rollout replay results",
        f"{len(runs)} runs under `{results_dir}`. Speedup = total vLLM (eager) generation time / the arm's, "
        "over batches with identical prompts. Generated by `python -m replay.analyze`.",
        "## Headline: speedup over stock vLLM per checkpoint",
        headline_table(rows),
        "## Response length",
        simple_table(rows, "length", [("step", "step"), ("max_new_tokens", "max len"), ("arm", "arm"),
                                      ("gen_s_mean", "gen s"), ("speedup", "speedup"),
                                      ("long_tail_s", "long tail s"), ("truncation_rate", "truncated")]),  # fmt: skip
        "## Sampling sensitivity (temperature x draft length)",
        simple_table(rows, "sampling", [("step", "step"), ("temperature", "T"), ("arm", "arm"), ("k", "k"),
                                        ("accept_len_mean", "accept len"), ("speedup", "speedup"),
                                        ("gen_s_mean", "gen s")]),  # fmt: skip
        "## Ablation: PillarAttn vs fixed window",
        simple_table(rows, "ablation", [("step", "step"), ("arm", "arm"), ("accept_len_mean", "accept len"),
                                        ("speedup", "speedup"), ("gen_s_mean", "gen s"),
                                        ("batch_size_mean", "mean batch")]),  # fmt: skip
        "## Distribution check: is the output distribution vLLM's?",
        verdict_text(verdict),
        distribution_table(dist),
        "## All runs",
        all_runs_table(rows),
    ]
    if missing:
        sections.append(
            "Runs without a vLLM baseline on the same prompts (no speedup): "
            + ", ".join(f"{tag} step {step}" for tag, step in missing)
        )
    if figure_paths:
        sections.append("## Figures\n" + "\n".join(f"![{os.path.basename(p)}](figures/{os.path.basename(p)})"
                                                   for p in figure_paths))  # fmt: skip
    summary = {"runs": rows, "distribution": dist, "verdict": verdict, "figures": figure_paths}
    common.write_text(os.path.join(results_dir, "summary.md"), "\n\n".join(sections))
    common.write_json(os.path.join(results_dir, "summary.json"), summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--alpha", type=float, default=0.05, help="family-wise level of the distribution check")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    results_dir = os.path.abspath(os.path.expanduser(args.results_dir))
    summary = analyze(results_dir, alpha=args.alpha, figures=not args.no_figures)
    if not summary["runs"]:
        common.log(f"[analyze] no replay results under {results_dir}")
        return 1
    common.log(f"[analyze] {len(summary['runs'])} runs -> {os.path.join(results_dir, 'summary.md')}")
    common.log("[analyze] " + verdict_text(summary["verdict"]).replace("\n", "\n[analyze] "))
    return 0


if __name__ == "__main__":
    common.run_main(main, "[analyze]")
