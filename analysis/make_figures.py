"""Report / poster figures for the vLLM-vs-SparseSpec GRPO runs and the rollout replay.

Usage:
    python analysis/make_figures.py results_h100            # writes results_h100/figures/*.png + numbers.md
    python analysis/make_figures.py results_h100 --poster   # same figures, poster-sized text -> figures_poster/

Inputs (results_h100/ has the run the report uses; run_all.sh writes the same layout to results_rerun/):
    results/{vllm_baseline_seed0,sparsespec_async_seed0}.timing.csv   per-step training metrics
    results/<exp>.step<N>.math500.jsonl                                 per-problem MATH-500 results
    replay/results/headline/*.json                                      replay runs (same checkpoints, same prompts)
    logs/*.log                                                          training console logs (step-1 ablation numbers)

Palette: the dataviz reference categorical slots, light mode, fixed order and validated
(the palette validator: all hard checks pass; contrast WARN -> every chart is direct-labeled
and every number is also in numbers.md).
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# --poster: same figures for a printed poster (text ~1.8x, lines ~1.5x, canvases 1.25x, long text wrapped)
POSTER = "--poster" in sys.argv
_args = [a for a in sys.argv[1:] if a not in ("--poster", "--captions")]
ROOT = _args[0] if _args else "results_h100"
FS, LW, FSZ = (1.8, 1.5, 1.25) if POSTER else (1.0, 1.0, 1.0)
OUT = os.path.join(ROOT, "figures_poster" if POSTER else "figures")


# Footnote captions under the figures: off (the poster/report text carries them). --captions turns them back on.
CAPTIONS = "--captions" in sys.argv


def footnote(draw, *args, **kwargs):
    """Draw a gray footnote caption only when captions are on."""
    if CAPTIONS:
        draw(*args, **kwargs)


def P(report: str, poster: str) -> str:
    """Report text, or the short poster version (the poster's own text carries the detail)."""
    return poster if POSTER else report
os.makedirs(OUT, exist_ok=True)

# ---- design tokens (reference palette, light mode) ----
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
COLOR = {  # colour follows the entity, fixed slot order
    "vllm": "#257de0",  # slot 1 blue: stock vLLM (eager, as verl trains)
    "sparsespec": "#f47230",  # slot 2 orange: SparseSpec (async)
    "vllm_graph": "#00b894",  # slot 3 aqua: stock vLLM + CUDA graphs
    "vllm_ngram": "#f2a600",  # slot 4 yellow: vLLM n-gram speculation
}
NAME = {
    "vllm": "vLLM (eager)",
    "vllm_graph": "vLLM + CUDA graphs",
    "vllm_ngram": "vLLM n-gram spec.",
    "sparsespec": "SparseSpec (async)",
}
RUN = {"vllm": "vllm_baseline_seed0", "sparsespec": "sparsespec_async_seed0"}

plt.rcParams.update({
    "font.size": 11 * FS, "axes.titlesize": 12 * FS, "axes.titleweight": "bold", "axes.labelsize": 11 * FS,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.titlecolor": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8 * LW, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})  # fmt: skip

numbers: list[str] = ["# Numbers behind the figures", ""]


def _fit_text(fig):
    """Wrap titles, suptitles and footnotes that are wider than the figure (word boundaries only)."""
    import textwrap

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    limit = fig.bbox.width * 0.97
    texts = list(fig.texts) + ([fig._suptitle] if fig._suptitle is not None else [])
    for ax in fig.axes:
        texts += [ax.title, ax._left_title, ax._right_title]
        texts += [t for t in ax.texts if t.get_transform() is ax.transAxes]
    for t in texts:
        s = t.get_text()
        width = t.get_window_extent(renderer).width if s else 0
        if width > limit:
            chars = max(20, int(max(len(line) for line in s.split("\n")) * limit / width))
            t.set_text("\n".join(textwrap.fill(line, chars) for line in s.split("\n")))


def save(fig, name):
    path = os.path.join(OUT, name)
    _fit_text(fig)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def table(title, header, rows):
    numbers.extend([f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    numbers.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    numbers.append("")


# ---------------------------------------------------------------- data
def load_timing(exp):
    with open(os.path.join(ROOT, "results", f"{exp}.timing.csv")) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals.append(float("nan"))
        out[k] = np.array(vals)
    return out


T = {arm: load_timing(exp) for arm, exp in RUN.items()}


def rolling(x, w=10):
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(len(x)):
        out[i] = np.nanmean(x[max(0, i - w + 1) : i + 1])
    return out


def step1_from_log(path):
    """Step-1 metrics from a training console log ('step:1 - key:value - ...')."""
    with open(path, errors="ignore") as f:
        for line in f:
            if "step:1 " in line and "timing_s/step" in line:
                return {k: float(v) for k, v in re.findall(r"([\w/@\-\.]+):([-\d\.eE+]+)", line)}
    return None


# ---------------------------------------------------------------- fig 1: replay headline
PAPER_ACCEPT = 6.16  # SparseSpec paper §5.3: accepted draft tokens of k=8, bonus token NOT counted


def accepted_drafts(accept_len_mean):
    """The paper's convention from our engine's metric (which counts the bonus token: accepted + 1)."""
    return accept_len_mean - 1.0


def accept_len(bs):
    """Accepted draft tokens per verify cycle, bonus token NOT counted (the paper's convention).
    SparseSpec: from the engine's accept_len_mean; vLLM n-gram: accepted / drafts from vLLM's counters."""
    es = [b.get("engine_stats") or {} for b in bs]
    if es[0].get("accept_len_mean") is not None:
        return accepted_drafts(float(np.mean([e["accept_len_mean"] for e in es])))
    sd = [e.get("spec_decode") or {} for e in es]
    drafts = sum(d.get("vllm:spec_decode_num_drafts", 0) for d in sd)
    if drafts:
        return sum(d.get("vllm:spec_decode_num_accepted_tokens", 0) for d in sd) / drafts
    return None


def replay_runs():
    runs = {}
    for p in glob.glob(os.path.join(ROOT, "replay", "results", "headline", "*.json")):
        rec = json.load(open(p))
        cfg, bs = rec.get("config", {}), rec["batches"]
        m = re.match(r"step(\d+)_([a-z_]+?)_T", os.path.basename(p))
        step, arm = int(m.group(1)), m.group(2)
        runs[(step, arm)] = {
            "gen_s": float(np.mean([b["gen_s"] for b in bs])),
            "tokens": float(np.mean([b["num_tokens"] for b in bs])),
            "reward": float(np.mean([b["reward_mean"] for b in bs])),
            "trunc": float(np.mean([b["truncation_rate"] for b in bs])),
            "tail": float(np.mean([b["tail"]["long_tail_s"] for b in bs])),
            "accept": accept_len(bs),
            "spec": (bs[0].get("engine_stats") or {}).get("spec_decode"),
            "curve": bs[0].get("unfinished_curve"),
            "batches": len(bs),
            "logprobs": cfg.get("logprobs"),
        }
    return runs


R = replay_runs()
steps = sorted({s for s, _ in R})
arms = [a for a in ("vllm", "vllm_graph", "vllm_ngram", "sparsespec") if any((s, a) in R for s in steps)]
fig, ax = plt.subplots(figsize=(7.2 * FSZ, 4.0 * FSZ))
width, gap = 0.8 / len(arms), 0.02
rows = []
for j, arm in enumerate(arms):
    xs, ys = [], []
    for i, s in enumerate(steps):
        if (s, arm) in R:
            xs.append(i + (j - (len(arms) - 1) / 2) * width)
            ys.append(R[(s, arm)]["gen_s"])
    ax.bar(xs, ys, width - gap, color=COLOR[arm], label=NAME[arm], zorder=2)
    for x, y, s in zip(xs, ys, [s for s in steps if (s, arm) in R]):
        base = R[(s, "vllm")]["gen_s"]
        ax.text(x, y + 6, f"{base / y:.2f}×", ha="center", va="bottom", fontsize=9 * FS, color=TEXT)
for s in steps:
    base = R[(s, "vllm")]["gen_s"]
    graph = R.get((s, "vllm_graph"), {}).get("gen_s")
    for arm in arms:
        if (s, arm) in R:
            r = R[(s, arm)]
            rows.append([s, NAME[arm], f"{r['gen_s']:.1f}", f"{base / r['gen_s']:.2f}×",
                         f"{graph / r['gen_s']:.2f}×" if graph else "-", f"{r['tokens'] / r['gen_s']:.0f}",
                         f"{r['tail']:.1f}", f"{r['reward']:.3f}", f"{r['trunc']:.3f}",
                         f"{r['accept']:.2f}" if r["accept"] else "-", r["batches"],
                         "on" if r["logprobs"] else "off"])  # fmt: skip
ax.set_xticks(range(len(steps)), [f"checkpoint step {s}" for s in steps])
ax.set_ylabel("generation time per RL batch (s)")
ax.set_title(P("Rollout replay: one GRPO batch (64 prompts × 8, T=1.0, ≤8192 tokens)",
                "Generation time per RL batch (replay)"), loc="left")
ax.set_ylim(0, max(r["gen_s"] for r in R.values()) * 1.13)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2 if POSTER else len(arms), handlelength=1.2)
note = "Labels: speedup over vLLM (eager). Same checkpoint, same prompts per group; H100 80GB."
if "vllm_ngram" in arms:
    note += ("\nn-gram ran without log-probs (vLLM 0.9.1 disables speculation for requests that ask for them);"
             "\nthe other arms return per-token log-probs as in training (about 5% of SparseSpec's time).")
if POSTER:
    note = "Labels: speedup over vLLM (eager)." + (" n-gram ran without log-probs (vLLM 0.9.1 limit)."
                                                    if "vllm_ngram" in arms else "")
footnote(ax.text, 0, -0.42 if POSTER else -0.30, note, transform=ax.transAxes, fontsize=9 * FS, color=TEXT2, va="top")
ax.grid(axis="x", visible=False)
save(fig, "fig1_replay_speedup.png")
table("Replay headline (mean per batch)",
      ["step", "arm", "gen s", "vs eager", "vs graphs", "tok/s", "long tail s", "reward", "truncated",
       "accepted drafts/cycle (no bonus)", "batches", "logprobs"], rows)  # fmt: skip

# ---------------------------------------------------------------- fig 2: long tail
s_tail = max(steps)
fig, ax = plt.subplots(figsize=(7.2 * FSZ, 3.8 * FSZ))
for k, arm in enumerate(("vllm", "vllm_graph", "sparsespec")):
    c = R.get((s_tail, arm), {}).get("curve")
    if not c:
        continue
    t, n = zip(*c)
    ax.step(t, n, where="post", color=COLOR[arm], linewidth=2 * LW, label=NAME[arm])
    ax.annotate(f"{t[-1]:.0f} s", xy=(t[-1], n[-1]), xytext=(t[-1] + 6, 30 + 45 * k), fontsize=9 * FS, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.8 * LW))  # fmt: skip
ax.set_xlabel("time since the batch was submitted (s)")
ax.set_ylabel("sequences still generating")
ax.set_title(P(f"Long tail of one RL batch (step-{s_tail} checkpoint, batch 0 of 512 sequences)",
                f"Long tail of one RL batch (step {s_tail})"), loc="left")
ax.legend(loc="upper right")
ax.set_ylim(0, 530)
save(fig, "fig2_long_tail.png")

# ---------------------------------------------------------------- fig 3: training curves
panels = [
    ("critic/score/mean", "reward (fraction correct)", None),
    ("response_length/mean", "mean response length (tokens)", None),
    ("response_length/clip_ratio", "truncated at 8192 tokens (fraction)", None),
    ("actor/kl_loss", "KL to reference (low_var_kl)", None),
]
fig, axs = plt.subplots(2, 2, figsize=(9.6 * FSZ, 6.2 * FSZ), sharex=True)
for ax, (key, label, _) in zip(axs.flat, panels):
    for arm in ("vllm", "sparsespec"):
        x, y = T[arm]["step"], T[arm][key]
        ax.plot(x, y, color=COLOR[arm], linewidth=0.8 * LW, alpha=0.35)
        ax.plot(x, rolling(y), color=COLOR[arm], linewidth=2 * LW, label=NAME[arm].replace(" (async)", "") + " arm")
    ax.set_title(label, loc="left", fontsize=11 * FS)
for ax in axs[1]:
    ax.set_xlabel("training step")
handles, labels = axs[0, 0].get_legend_handles_labels()
fig.suptitle(P("GRPO on Qwen3-0.6B, MATH L3-5: thin = per step, bold = 10-step mean (one seed per arm)",
               "Training curves (bold = 10-step mean)"),
             x=0.01, ha="left", fontsize=12 * FS, fontweight="bold")  # fmt: skip
fig.tight_layout(rect=(0, 0, 1, 0.91 if POSTER else 0.93))
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95 if POSTER else 0.955), ncol=2)
save(fig, "fig3_training_curves.png")
rows = []
for lo in range(1, 101, 10):
    r = [f"{lo}-{lo + 9}"]
    for key in ("critic/score/mean", "response_length/mean", "response_length/clip_ratio", "timing_s/gen", "timing_s/step"):
        for arm in ("vllm", "sparsespec"):
            v = np.nanmean(T[arm][key][lo - 1 : lo + 9])
            r.append(f"{v:.3f}" if v < 10 else f"{v:.0f}")
    rows.append(r)
table("Training, 10-step means (vLLM / SparseSpec)",
      ["steps", "reward vLLM", "reward SS", "len vLLM", "len SS", "trunc vLLM", "trunc SS",
       "gen s vLLM", "gen s SS", "step s vLLM", "step s SS"], rows)  # fmt: skip

# ---------------------------------------------------------------- fig 4: wall clock
fig, ax = plt.subplots(figsize=(7.2 * FSZ, 3.8 * FSZ))
for arm in ("vllm", "sparsespec"):
    cum = np.cumsum(T[arm]["timing_s/step"]) / 3600
    ax.plot(T[arm]["step"], cum, color=COLOR[arm], linewidth=2 * LW, label=NAME[arm].replace(" (async)", "") + " arm")
    ax.text(T[arm]["step"][-1] + 1.5, cum[-1], f"{cum[-1]:.1f} h", va="center", fontsize=10 * FS, color=TEXT)
total = {arm: np.sum(T[arm]["timing_s/step"]) / 3600 for arm in T}
ax.set_xlabel("training step")
ax.set_ylabel("cumulative training time (h)")
ax.set_title(f"100 GRPO steps: {total['vllm']:.1f} h → {total['sparsespec']:.1f} h "
             f"({total['vllm'] / total['sparsespec']:.2f}×" + P(" end to end)", ")"), loc="left")  # fmt: skip
ax.set_xlim(0, 108)
ax.legend(loc="upper left")
save(fig, "fig4_wallclock.png")

# ---------------------------------------------------------------- fig 5: step breakdown
phases = [("timing_s/gen", "generation"), ("timing_s/old_log_prob", "old log-prob"),
          ("timing_s/ref", "reference log-prob"), ("timing_s/update_actor", "actor update")]  # fmt: skip
shade = ["#191919", "#8c8c8c", "#b3b3b3", "#d9d9d9"]  # neutral steps for phases; arm identity is the row label
fig, ax = plt.subplots(figsize=(8.4 * FSZ, 2.8 * FSZ))
rows = []
for yi, arm in enumerate(("sparsespec", "vllm")):
    left = 0.0
    total_s = np.nanmean(T[arm]["timing_s/step"])
    for (key, label), col in zip(phases, shade):
        v = np.nanmean(T[arm][key])
        color = COLOR[arm] if key == "timing_s/gen" else col
        legend_label = label if (yi == 0 and key != "timing_s/gen") else None
        ax.barh(yi, v - 1.0, left=left, color=color, height=0.55, label=legend_label, zorder=2)
        if key == "timing_s/gen":
            ax.text(left + v / 2, yi, f"generation {v:.0f} s", ha="center", va="center", fontsize=10 * FS, color=SURFACE)
        elif v > 40:
            ax.text(left + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=9 * FS, color=TEXT)
        left += v
    other = total_s - left
    ax.text(total_s + 6, yi, f"{total_s:.0f} s/step", va="center", fontsize=10 * FS, color=TEXT)
    rows.append([NAME[arm]] + [f"{np.nanmean(T[arm][k]):.1f}" for k, _ in phases] + [f"{other:.1f}", f"{total_s:.1f}"])
ax.set_yticks([0, 1], ["SparseSpec arm", "vLLM arm"])
ax.set_xlabel("mean seconds per training step (100 steps)")
ax.set_xlim(0, max(np.nanmean(T[a]["timing_s/step"]) for a in T) * 1.18)
ax.set_title("Where a training step goes (mean over 100 steps)", loc="left")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, handlelength=1.2)
save(fig, "fig5_step_breakdown.png")
table("Mean seconds per training step", ["arm"] + [l for _, l in phases] + ["other", "total"], rows)

# ---------------------------------------------------------------- fig 6: MATH-500
fig, ax = plt.subplots(figsize=(7.2 * FSZ, 3.8 * FSZ))
rows = []
offs = {"vllm": -1.0, "sparsespec": 1.0}
for arm, exp in RUN.items():
    pts = []
    for p in glob.glob(os.path.join(ROOT, "results", f"{exp}.step*.math500.jsonl")):
        s = int(re.search(r"\.step(\d+)\.", p).group(1))
        per = np.array([json.loads(l)["pass_at_1"] for l in open(p)])
        pts.append((s, per.mean(), 1.96 * per.std(ddof=1) / math.sqrt(len(per))))
    pts.sort()
    s, m, ci = map(np.array, zip(*pts))
    ax.errorbar(s + offs[arm], m, yerr=ci, color=COLOR[arm], linewidth=2 * LW, marker="o", markersize=7 * LW,
                capsize=3 * LW, label=NAME[arm].replace(" (async)", "") + " arm")  # fmt: skip
    rows += [[NAME[arm], int(a), f"{b:.4f}", f"±{c:.4f}"] for a, b, c in pts]
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("checkpoint (training step; 0 = base model)")
ax.set_ylabel("MATH-500 pass@1")
ax.set_title(P("Held-out accuracy, same evaluator for both arms (stock vLLM, 4 samples, T=1.0)",
                "MATH-500 accuracy (same evaluator for both)"), loc="left")
if POSTER:
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    footnote(ax.text, 0, -0.46, "Error bars: 95% CI over 500 problems.", transform=ax.transAxes, fontsize=9 * FS, color=TEXT2)
else:
    ax.legend(loc="lower right")
    footnote(ax.text, 0, -0.26, "Error bars: 95% CI over the 500 problems. Points offset ±1 step for legibility.",
            transform=ax.transAxes, fontsize=9 * FS, color=TEXT2)  # fmt: skip
save(fig, "fig6_math500.png")
table("MATH-500 pass@1 (95% CI over problems)", ["arm", "step", "pass@1", "CI"], sorted(rows, key=lambda r: (r[1], r[0])))

# ---------------------------------------------------------------- fig 7: what the async fix bought (step 1)
logs = os.path.join(ROOT, "logs")
cands = [
    (P("vLLM (eager)\nbaseline", "vLLM\neager"), "vllm", os.path.join(logs, "vllm_baseline_seed0.log")),
    (P("SparseSpec\nsync wrapper", "SparseSpec\nsync"), "sparsespec", os.path.join(logs, "sparsespec_seed0.log")),
    (P("SparseSpec async\n1 CUDA queue", "async,\n1 CUDA queue"), "sparsespec",
     os.path.join(logs, "sparsespec_async_seed0.attempt0_maxconn1.log")),
    (P("SparseSpec async\n(final)", "async\n(final)"), "sparsespec", os.path.join(logs, "sparsespec_async_seed0.log")),
]  # fmt: skip
bars = [(lab, arm, step1_from_log(p)) for lab, arm, p in cands if os.path.exists(p)]
bars = [(lab, arm, d) for lab, arm, d in bars if d]
fig, ax = plt.subplots(figsize=(8.4 * FSZ, 4.1 * FSZ))
rows = []
for i, (lab, arm, d) in enumerate(bars):
    g = d["timing_s/gen"]
    ax.bar(i, g, 0.6, color=COLOR[arm], zorder=2)
    acc = d.get("sparsespec/accept_len_mean")
    acc = accepted_drafts(acc) if acc else None
    ax.text(i, g + 15, f"{g:.0f} s" + (f"\n{acc:.2f} of 8 accepted" if acc else ""), ha="center", va="bottom",
            fontsize=9 * FS)
    rows.append([lab.replace("\n", " "), f"{g:.1f}", f"{acc:.2f}" if acc else "-",
                 f"{d.get('response_length/mean', float('nan')):.0f}",
                 f"{d.get('training/rollout_probs_diff_mean', float('nan')):.5f}"])  # fmt: skip
ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=10 * FS)
footnote(ax.text, 0, -0.40 if POSTER else -0.24,
        P("'1 CUDA queue': verl's CUDA_DEVICE_MAX_CONNECTIONS=1 serialises the engine's two streams. "
          "Final run: 8 (CUDA default).", "'1 CUDA queue': verl's CUDA_DEVICE_MAX_CONNECTIONS=1."),
        transform=ax.transAxes, fontsize=9 * FS, color=TEXT2)  # fmt: skip
ax.set_ylabel("step-1 generation time (s)")
ax.set_ylim(0, max(b[2]["timing_s/gen"] for b in bars) * 1.25)
ax.set_title(P("Training step 1 (same base weights, same prompts): the engine's scheduling mode",
                "Step-1 generation time by scheduling mode"), loc="left")
ax.grid(axis="x", visible=False)
save(fig, "fig7_async_fix_step1.png")
table("Step 1 of each training attempt",
      ["attempt", "gen s", "accepted drafts of 8 (no bonus)", "mean len", "rollout_probs_diff_mean"], rows)

# ---------------------------------------------------------------- fig 8: engine health over training
fig, axs = plt.subplots(1, 2, figsize=(9.6 * FSZ, 3.2 * FSZ))
x = T["sparsespec"]["step"]
axs[0].plot(x, accepted_drafts(T["sparsespec"]["sparsespec/accept_len_mean"]), color=COLOR["sparsespec"],
            linewidth=2 * LW)
axs[0].axhline(PAPER_ACCEPT, color=TEXT2, linewidth=1 * LW, linestyle="--")
axs[0].text(2, PAPER_ACCEPT + 0.04, P("paper: 6.16 (Qwen3-1.7B-14B, AIME etc.)", "paper: 6.16"), color=TEXT2,
            fontsize=9 * FS, va="bottom")
axs[0].set_ylim(4.5, 7.0)
axs[0].set_title(P("accepted draft tokens per cycle (of 8, bonus not counted)", "accepted drafts (of 8)"),
                 loc="left", fontsize=11 * FS)
axs[1].plot(x, T["sparsespec"]["training/rollout_probs_diff_mean"], color=COLOR["sparsespec"], linewidth=2 * LW)
axs[1].set_ylim(0, 0.01)
# verl 0.5.0 ray_trainer.py: |exp(rollout_log_probs) - exp(old_log_probs)|, i.e. a PROBABILITY gap per token
axs[1].set_title(P("engine vs trainer |Δ probability|, mean per token", "engine vs trainer |Δ prob.|"), loc="left",
                 fontsize=11 * FS)
for ax in axs:
    ax.set_xlabel("training step")
fig.suptitle("SparseSpec engine over the 100-step run", x=0.01, ha="left", fontsize=12 * FS, fontweight="bold")
fig.tight_layout(w_pad=3 if POSTER else 1.08)
save(fig, "fig8_engine_health.png")
a = accepted_drafts(T["sparsespec"]["sparsespec/accept_len_mean"])
d = T["sparsespec"]["training/rollout_probs_diff_mean"]
table("SparseSpec engine health over training", ["metric", "mean", "min", "max"],
      [["accepted drafts of 8 (bonus not counted; paper: 6.16)", f"{np.nanmean(a):.3f}", f"{np.nanmin(a):.3f}", f"{np.nanmax(a):.3f}"],
       ["rollout_probs_diff_mean (|Δ probability|, not log-prob)", f"{np.nanmean(d):.5f}", f"{np.nanmin(d):.5f}", f"{np.nanmax(d):.5f}"]])  # fmt: skip

# ---------------------------------------------------------------- fig 9: speedup across training
# Per-TOKEN generation time: the arms generate different responses each step, so raw step time would mix
# engine speed with response length. Two stacked panels on one step axis (never a second y-axis).
x = T["vllm"]["step"]
ratio = T["vllm"]["timing_per_token_ms/gen"] / T["sparsespec"]["timing_per_token_ms/gen"]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6 * FSZ, 5.0 * FSZ), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
ax1.plot(x, ratio, color=COLOR["sparsespec"], linewidth=0.9 * LW, alpha=0.4)
ax1.plot(x, rolling(ratio), color=COLOR["sparsespec"], linewidth=2.2 * LW)
ax1.axhline(1.0, color=TEXT2, linewidth=1 * LW, linestyle="--")
ax1.text(101.5, 1.015, "1.0× = vLLM", va="bottom", fontsize=9 * FS, color=TEXT2)
ax1.text(101.5, rolling(ratio)[-1], f"{rolling(ratio)[-1]:.2f}×", va="center", fontsize=10 * FS, color=TEXT)
ax1.set_ylim(0.8, max(1.9, np.nanmax(ratio) * 1.05))
ax1.set_title(P("generation speedup per token (vLLM arm ÷ SparseSpec arm): thin = per step, bold = 10-step mean",
                 "per-token generation speedup (bold = 10-step mean)"), loc="left", fontsize=11 * FS)  # fmt: skip
acc = accepted_drafts(T["sparsespec"]["sparsespec/accept_len_mean"])
ax2.plot(x, acc, color=COLOR["sparsespec"], linewidth=2 * LW)
ax2.set_ylim(4.8, 6.0)
ax2.set_title(P("SparseSpec accepted draft tokens per cycle (of 8, bonus not counted)", "accepted drafts (of 8)"),
              loc="left", fontsize=11 * FS)
ax2.set_xlabel("training step")
ax2.set_xlim(0, 112)
fig.suptitle(P("The speedup holds as the policy trains: the self-drafter does not go stale",
               "Speedup holds through training"),
             x=0.01, ha="left", fontsize=12 * FS, fontweight="bold")  # fmt: skip
footnote(fig.text, 0.01, -0.02, P("Each step: same prompts in both arms, different sampled responses. One seed per arm.",
                        "Same prompts each step, different samples; one seed per arm."),
         fontsize=9 * FS, color=TEXT2)  # fmt: skip
fig.tight_layout()
save(fig, "fig9_speedup_over_training.png")
table("Per-token generation speedup across training (vLLM / SparseSpec)", ["steps", "mean speedup", "min", "max"],
      [[f"{lo}-{lo + 9}", f"{np.nanmean(ratio[lo - 1:lo + 9]):.3f}", f"{np.nanmin(ratio[lo - 1:lo + 9]):.3f}",
        f"{np.nanmax(ratio[lo - 1:lo + 9]):.3f}"] for lo in range(1, 101, 10)]
      + [["all", f"{np.nanmean(ratio):.3f}", f"{np.nanmin(ratio):.3f}", f"{np.nanmax(ratio):.3f}"]])  # fmt: skip

# ---------------------------------------------------------------- fig 10: bytes read per decode step (estimate)
# Inputs, all from the runs' own logs: Qwen3-0.6B KV = 28 layers x 8 KV heads x 128 dims x 2 (K,V) x 2 bytes
# = 114,688 B/token (engine log: 112.0 KiB/token); vLLM KV pool at gpu_memory_utilization=0.45 = 269,728 tokens
# (vLLM log); weights 1.11 GiB (engine log). SparseSpec drafts read budget_ratio=0.05 of the context.
KV_B_PER_TOKEN = 28 * 8 * 128 * 2 * 2
POOL_TOKENS = 269_728
WEIGHTS_GB = 1.11 * 2**30 / 1e9
TAIL_SEQS, TAIL_CTX = 10, 8_500
scen = [
    ("decode step, KV pool full\n(bulk of the rollout)", POOL_TOKENS * KV_B_PER_TOKEN / 1e9),
    (f"decode step, long tail\n(~{TAIL_SEQS} sequences × ~{TAIL_CTX / 1000:.1f}K tokens left)",
     TAIL_SEQS * TAIL_CTX * KV_B_PER_TOKEN / 1e9),
    ("SparseSpec draft step, pool full\n(reads 5% of the KV cache)", 0.05 * POOL_TOKENS * KV_B_PER_TOKEN / 1e9),
]  # fmt: skip
fig, ax = plt.subplots(figsize=(8.4 * FSZ, 3.2 * FSZ))
rows = []
for yi, (lab, kv) in enumerate(reversed(scen)):
    ax.barh(yi, WEIGHTS_GB - 0.15, color="#8c8c8c", height=0.55, label="model weights" if yi == 0 else None, zorder=2)
    ax.barh(yi, kv, left=WEIGHTS_GB, color=COLOR["vllm"], height=0.55, label="KV cache" if yi == 0 else None, zorder=2)
    ax.text(WEIGHTS_GB + kv + 0.4, yi, f"{WEIGHTS_GB + kv:.1f} GB  (KV {100 * kv / (kv + WEIGHTS_GB):.0f}%)",
            va="center", fontsize=10 * FS, color=TEXT)  # fmt: skip
for lab, kv in scen:
    rows.append([lab.replace("\n", " "), f"{WEIGHTS_GB:.2f}", f"{kv:.2f}", f"{100 * kv / (kv + WEIGHTS_GB):.0f}%"])
ax.set_yticks(range(len(scen)), [s[0] for s in reversed(scen)], fontsize=9 * FS)
ax.set_xlabel("GB read from GPU memory per forward pass")
ax.set_xlim(0, (WEIGHTS_GB + scen[0][1]) * 1.35)
ax.set_title(P("Decoding is dominated by reading the KV cache, not the weights (estimate)",
                "GB read per forward pass (calculated)"), loc="left")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
footnote(ax.text, 0, -0.30, f"Assumes 112 KiB/token (Qwen3-0.6B, bf16), weights {WEIGHTS_GB:.1f} GB, and vLLM's KV pool at 45% "
        f"GPU memory = {POOL_TOKENS:,} tokens (from its log).\nActivations and GEMM traffic ignored.",
        transform=ax.transAxes, fontsize=8.5 * FS, color=TEXT2, va="top")  # fmt: skip
save(fig, "fig10_bytes_per_step.png")
table("Bytes read per forward pass (estimate)", ["scenario", "weights GB", "KV GB", "KV share"], rows)

# ---------------------------------------------------------------- fig 11: one GRPO step, vLLM baseline (motivation)
# Composite of two measured sources: the rollout is one replay batch (per-sequence finish times, all 512
# sequences submitted at t=0; a line runs to the time its sequence finished, waiting included), the phases
# after it are the vLLM arm's mean measured durations over 100 training steps.
TL_STEP = 25
tl_path = glob.glob(os.path.join(ROOT, "replay", "results", "headline", f"step{TL_STEP}_vllm_T1_*.json"))
if tl_path:
    tl_batch = json.load(open(tl_path[0]))["batches"][0]
    finish = np.sort([s["finish_s"] for s in tl_batch["samples"]])
    roll_end = float(tl_batch["gen_s"])
    t90 = float(np.quantile(finish, 0.9))
    phases_after = [  # (label, seconds) from the vLLM arm's training logs
        ("log-probs",  # old + reference log-prob passes
         float(np.nanmean(T["vllm"]["timing_s/old_log_prob"]) + np.nanmean(T["vllm"]["timing_s/ref"]))),
        (P("actor\nupdate", "update"), float(np.nanmean(T["vllm"]["timing_s/update_actor"]))),
    ]  # fmt: skip
    rest = sum(v for _, v in phases_after)
    share = roll_end / (roll_end + rest)
    fig, ax = plt.subplots(figsize=(9.0 * FSZ, 3.8 * FSZ))
    TL_EVERY = 4  # every 4th sequence: 512 lines merge into a solid shape at figure size
    shown = finish[::TL_EVERY]
    ax.hlines(np.arange(len(finish))[::TL_EVERY], 0, shown, color=COLOR["vllm"], linewidth=1.1 * LW)
    ax.axvspan(t90, roll_end, color=COLOR["vllm"], alpha=0.08, linewidth=0)
    ax.annotate(P(f"slowest 10% of sequences:\nlast {roll_end - t90:.0f} s", f"slowest 10%:\n{roll_end - t90:.0f} s"),
                xy=((t90 + roll_end) / 2, len(finish) * 0.95), xytext=(roll_end * 0.62, len(finish) * 0.42),
                fontsize=10 * FS, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.8 * LW))  # fmt: skip
    left = roll_end
    for (lab, v), col in zip(phases_after, ("#8c8c8c", "#b3b3b3")):
        ax.add_patch(plt.Rectangle((left + 1.5, 0), v - 3, len(finish), color=col, linewidth=0, zorder=2))
        ax.text(left + v / 2, len(finish) / 2, f"{lab}  {v:.0f} s" if POSTER else f"{lab}\n{v:.0f} s",
                ha="center", va="center", fontsize=9 * FS, color=TEXT, zorder=3,
                rotation=90 if POSTER else 0)  # fmt: skip
        left += v
    if not POSTER:  # the poster title carries it
        ax.text(roll_end / 2, len(finish) * 1.06,
                f"rollout (generation): {roll_end:.0f} s = {100 * share:.0f}% of the step",
                ha="center", va="bottom", fontsize=11 * FS, color=TEXT, fontweight="bold")  # fmt: skip
    ax.set_xlim(0, left * 1.01)
    ax.set_ylim(0, len(finish) * (1.04 if POSTER else 1.18))
    ax.set_xlabel("time within one training step (s)")
    ax.set_ylabel(P(f"sequences, sorted by finish time\n(every {TL_EVERY}th of {len(finish)})", "sequences"))
    ax.set_yticks([0, 256, 512])
    ax.grid(axis="y", visible=False)
    ax.set_title(P("One GRPO training step (vLLM baseline): rollout dominates, and waits on its slowest sequences",
                   f"One GRPO step (vLLM): rollout = {100 * share:.0f}% of the time"), loc="left")
    footnote(ax.text, 0, -0.3, f"Rollout: one measured replay batch (step-{TL_STEP} checkpoint, {len(finish)} "
             "sequences, each line ends when its sequence finished). Later phases: mean measured durations over "
             "100 training steps.", transform=ax.transAxes, fontsize=9 * FS, color=TEXT2, va="top")  # fmt: skip
    save(fig, "fig11_grpo_step_timeline.png")
    table("One GRPO step, vLLM baseline (fig 11)", ["part", "seconds", "source"],
          [["rollout (one batch)", f"{roll_end:.1f}", f"replay, step-{TL_STEP} checkpoint, batch 0"],
           ["slowest 10% of sequences", f"{roll_end - t90:.1f}", "same batch: gen_s minus 90th-percentile finish"]]
          + [[lab.replace("\n", " "), f"{v:.1f}", "vLLM arm, mean of 100 training steps"] for lab, v in phases_after]
          + [["rollout share of the step", f"{100 * share:.1f}%", "composite"]])  # fmt: skip

# ---------------------------------------------------------------- fig 12: where a vLLM-arm step goes (motivation)
# One source only: the vLLM arm's own training logs, mean of 100 steps. Donut: one dominant slice, 3 slices,
# start at 12 o'clock clockwise, direct labels, white gaps.
v_step = float(np.nanmean(T["vllm"]["timing_s/step"]))
v_gen = float(np.nanmean(T["vllm"]["timing_s/gen"]))
v_upd = float(np.nanmean(T["vllm"]["timing_s/update_actor"]))
v_lp = v_step - v_gen - v_upd  # old + reference log-probs (~46 s) + reward/advantage/bookkeeping (~2 s)
slices = [("generation (rollout)", v_gen, COLOR["vllm"]), ("actor update", v_upd, "#8c8c8c"),
          ("log-probs + other", v_lp, "#c7c7c7")]  # fmt: skip
fig, ax = plt.subplots(figsize=(5.6 * FSZ, 4.6 * FSZ))
wedges, _ = ax.pie([v for _, v, _ in slices], colors=[c for _, _, c in slices], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.38, edgecolor=SURFACE, linewidth=2.5 * LW))  # fmt: skip
ax.text(0, 0.08, f"{100 * v_gen / v_step:.0f}%", ha="center", va="center", fontsize=26 * FS, fontweight="bold",
        color=TEXT)  # fmt: skip
ax.text(0, -0.22, "generation", ha="center", va="center", fontsize=11 * FS, color=TEXT2)
LABEL_Y = [-0.75, 0.05, 0.85]  # generation (right, low), update and log-probs (left, well apart): no overlaps
for w, (lab, v, _), ly in zip(wedges, slices, LABEL_Y):
    ang = np.deg2rad((w.theta1 + w.theta2) / 2)
    x, y = np.cos(ang), np.sin(ang)
    ax.annotate(f"{lab}\n{v:.0f} s ({100 * v / v_step:.0f}%)", xy=(0.81 * x, 0.81 * y),
                xytext=(1.25 * np.sign(x), ly),
                ha="left" if x > 0 else "right", va="center", fontsize=10 * FS, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.8 * LW))  # fmt: skip
ax.set_aspect("equal")
ax.set_xlim(-1.25, 1.25)
ax.set_ylim(-1.15, 1.15)
ax.set_title(P(f"Where a GRPO training step goes (vLLM baseline, mean of 100 steps, {v_step:.0f} s)",
               f"One GRPO step (vLLM): {v_step:.0f} s"), loc="left", pad=14 * FS)  # fmt: skip
save(fig, "fig12_vllm_step_pie.png")
table("vLLM arm: mean training step (fig 12)", ["part", "seconds", "share"],
      [[lab.replace("\n", " "), f"{v:.1f}", f"{100 * v / v_step:.1f}%"] for lab, v, _ in slices]
      + [["total step", f"{v_step:.1f}", "100%"]])  # fmt: skip

table("End-to-end training time", ["arm", "hours (sum of step times)", "mean s/step"],
      [[NAME[a].replace(" (async)", "") + " arm", f"{total[a]:.2f}", f"{np.nanmean(T[a]['timing_s/step']):.1f}"]
       for a in ("vllm", "sparsespec")])  # fmt: skip

with open(os.path.join(OUT, "numbers.md"), "w") as f:
    f.write("\n".join(numbers) + "\n")
print("wrote", os.path.join(OUT, "numbers.md"))
