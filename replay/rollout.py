"""Rollout replay, one run: one saved checkpoint, one engine ("arm"), one sampling config.

From the repo root (``replay/run_replay.sh`` runs every experiment this way):

    PYTHONPATH=. python -m replay.rollout --ckpt $CKPT_ROOT/vllm_baseline_seed0/hf/global_step_25 --step 25 \\
        --arm sparsespec --tag headline --num-batches 4

Run the ``vllm*`` arms in the baseline env (``verl-baseline``, stock vLLM
0.9.1) and the ``sparsespec*`` arms in the SparseSpec env (``verl-sparsespec``).

Arms
    vllm                  stock vLLM configured as verl 0.5.0's ``vLLMRollout`` runs it for the baseline arm
                          (``integration/gates/gate_b_vllm_greedy.py::engine_kwargs``): bf16, ``enforce_eager=True``,
                          chunked prefill with 10240 batched tokens, prefix caching, seed 0
    vllm_graph            the same with CUDA graphs (``enforce_eager=False``). The baseline trains eager while the
                          SparseSpec arm keeps graphs (STATUS.md, "Fairness"); this arm says how much of the
                          speedup over ``vllm`` is graphs rather than speculation
    vllm_ngram            ``vllm`` + vLLM V1's n-gram speculation (``--ngram-tokens`` 5, prompt lookup 1..7, as
                          upstream's ``scripts/eval_vllm_ngram.sh``): existing training-free speculative decoding
    sparsespec            ``SparseSpecEngine`` with PillarAttn, configured as ``baseline/run_seed_sparsespec.sh``
    sparsespec_streaming  the same engine with the fixed-window draft (first 4 tokens + most recent), the ablation
    reference             HF ``ReferenceEngine``: exists for the CPU tests of this script, not a timing baseline

Batch
    ``--num-prompts`` (64) MATH training prompts, built exactly as verl's
    ``RLHFDataset`` builds them (``integration.gates.common.load_math_prompts``:
    seed-shuffled rows of the training parquet, overlong prompts skipped), each
    repeated ``--n`` (8) times in a row like verl's ``repeat(interleave=True)``:
    512 sequences, as one GRPO step. ``--num-batches`` batches use disjoint
    prompts, drawn from one shuffle, so every arm with the same ``--prompt-seed``
    sees the same prompts in the same batches (the analysis checks the hashes).

Timing
    ``gen_s`` is the wall time from submitting a batch to its last response,
    measured the same way for every arm: no engine start-up, weight loading,
    warm-up or grading. Before the first timed batch every arm generates one
    short untimed warm-up batch. Per sequence, the time it finished (seconds
    since submission) is recorded, for the long-tail metrics.

    vLLM is driven through ``llm.llm_engine`` exactly as ``LLM.generate`` drives
    it (``add_request`` for every prompt, then ``step()`` until nothing is
    unfinished; ``RequestOutputKind.FINAL_ONLY`` as ``LLM`` sets it), which is
    what lets it record when each request finished. SparseSpec reports that
    from its scheduler (``SparseSpecEngine.last_timeline``).

Rewards
    Every response is decoded with ``skip_special_tokens=True`` (verl's reward
    manager) and scored by ``baseline/reward.py::compute_score``, the training
    reward, against the row's ground truth.

Output
    ``<out-dir>/<tag>/<run name>.json`` (git-ignored), rewritten after every
    batch: the config, per batch the timing, the long-tail metrics, the
    unfinished-sequence curve, the engine's own statistics and one record per
    sample (prompt, response length, finish reason, reward); environment and
    versions. ``complete`` is true once every batch is in. Rerunning with the
    same config resumes after the last finished batch and does nothing if the
    run is complete (``--force`` starts over).

Exit status: 0 the run is complete and every response met the response
contract, 1 some did not (they are listed in the file), 3 an unexpected
exception (``integration.gates.common.run_main``).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import sys
import time
from typing import Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from integration.gates import common  # noqa: E402
from replay import metrics  # noqa: E402

RESULT_KIND = "replay_rollout"
RESULT_FORMAT = 1
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "replay", "results")

# arm -> how to build it (see the module docstring)
ARMS = {
    "vllm": {"engine": "vllm", "enforce_eager": True, "speculation": None},
    "vllm_graph": {"engine": "vllm", "enforce_eager": False, "speculation": None},
    "vllm_ngram": {"engine": "vllm", "enforce_eager": True, "speculation": "ngram"},
    "sparsespec": {"engine": "sparsespec", "kv_cache": "pillar"},
    "sparsespec_streaming": {"engine": "sparsespec", "kv_cache": "streaming"},
    "reference": {"engine": "reference", "kv_cache": "pillar"},
}
# the arm every other arm's speedup is relative to
BASELINE_ARM = "vllm"

NGRAM_PROMPT_LOOKUP_MIN = 1
NGRAM_PROMPT_LOOKUP_MAX = 7
WARMUP_PROMPTS = 2
WARMUP_MAX_NEW_TOKENS = 32
TIMELINE_POINTS = 400  # points kept of each per-step timeline


@dataclasses.dataclass
class BatchOutput:
    """What one arm returns for one batch, in the order the prompts were given."""

    token_ids: list[list[int]]
    finish_reasons: list[str]
    gen_s: float
    finish_s: list[float] | None  # per sequence, seconds since submission (None: the engine cannot tell)
    timeline: list | None  # per step: (t, unfinished) for vLLM, (t, running, in_flight) for SparseSpec
    engine_stats: dict


# ----------------------------------------------------------------------------
# prompts and rewards
# ----------------------------------------------------------------------------
def load_reward_fn():
    """``compute_score`` of baseline/reward.py, the training reward (loaded by path, as verl does)."""
    path = os.path.join(REPO_ROOT, "baseline", "reward.py")
    spec = importlib.util.spec_from_file_location("_sparsespec_replay_reward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_score


def load_replay_prompts(tokenizer, num_prompts: int, data_path: str | None, seed: int, max_prompt_length: int) -> dict:
    """``num_prompts`` training prompts (token ids), their parquet rows, data sources and ground truths.

    Needs the training parquet of baseline/prepare_data.py: the ground truths
    are read from it, so the HF-dataset fallback of the gates is not offered."""
    path = os.path.expanduser(data_path) if data_path else common.DEFAULT_TRAIN_PARQUET
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"training parquet not found: {path}. Write it with `python baseline/prepare_data.py` or pass --data"
        )
    import pandas as pd

    prompts, meta = common.load_math_prompts(
        tokenizer, num_prompts, data_path=path, seed=seed, max_prompt_length=max_prompt_length, return_meta=True
    )
    frame = pd.read_parquet(path, columns=["data_source", "reward_model"])
    truths = [str(frame["reward_model"].iloc[row]["ground_truth"]) for row in meta["rows"]]
    sources = [str(frame["data_source"].iloc[row]) for row in meta["rows"]]
    return {"prompts": prompts, "rows": list(meta["rows"]), "ground_truths": truths, "data_sources": sources,
            "source": meta["source"], "num_rows_available": meta["num_rows_available"]}  # fmt: skip


def score_samples(
    tokenizer, reward_fn, batch: int, rows: Sequence[int], truths, sources, n: int, output: BatchOutput, eos_ids
) -> list[dict]:
    """One record per sample; sample j of prompt i is sequence ``i * n + j`` (interleaved)."""
    records = []
    for index, (tokens, reason) in enumerate(zip(output.token_ids, output.finish_reasons)):
        prompt_index, sample = divmod(index, n)
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        reward = float(reward_fn(sources[prompt_index], text, truths[prompt_index]))
        records.append(
            {
                "batch": batch,
                "prompt_key": f"row{rows[prompt_index]}",
                "sample": sample,
                "response_len": len(tokens),
                "finish_reason": reason,
                "ends_with_eos": bool(tokens) and tokens[-1] in eos_ids,
                "reward": reward,
                "finish_s": None if output.finish_s is None else output.finish_s[index],
            }
        )
    return records


def contract_problems(output: BatchOutput, max_new_tokens: int, eos_ids) -> list[str]:
    """Responses that break the rollout contract both engines share (serve/rl/base.py)."""
    problems = []
    for i, (tokens, reason) in enumerate(zip(output.token_ids, output.finish_reasons)):
        if not tokens:
            problems.append(f"sequence {i}: empty response")
        elif len(tokens) > max_new_tokens:
            problems.append(f"sequence {i}: {len(tokens)} tokens > max_new_tokens {max_new_tokens}")
        elif reason == "stop" and tokens[-1] not in eos_ids:
            problems.append(f"sequence {i}: finish_reason stop but the last token {tokens[-1]} is not an EOS")
        elif reason == "length" and len(tokens) != max_new_tokens:
            problems.append(f"sequence {i}: finish_reason length after {len(tokens)} of {max_new_tokens} tokens")
        elif reason not in ("stop", "length"):
            problems.append(f"sequence {i}: finish_reason {reason!r}")
        if len(problems) >= 20:
            problems.append("... (first 20 shown)")
            break
    if output.finish_s is not None and len(output.finish_s) != len(output.token_ids):
        problems.append(f"{len(output.finish_s)} finish times for {len(output.token_ids)} sequences")
    return problems


# ----------------------------------------------------------------------------
# vLLM arms
# ----------------------------------------------------------------------------
def vllm_llm_kwargs(args, arm: str, model_dir: str) -> dict:
    """``vllm.LLM`` arguments: the baseline's (gate 3b's ``engine_kwargs``) plus the arm's changes."""
    from integration.gates import gate_b_vllm_greedy

    spec = ARMS[arm]
    base = argparse.Namespace(
        gpu_memory_utilization=args.mem_fraction,
        max_model_len=args.max_prompt_length + args.max_new_tokens,  # verl: prompt_length + response_length
        seed=args.engine_seed,
    )
    kwargs = gate_b_vllm_greedy.engine_kwargs(base, model_dir)
    kwargs["enforce_eager"] = bool(spec["enforce_eager"]) and not args.vllm_cuda_graph
    if spec["speculation"] == "ngram":
        kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": args.ngram_tokens,
            "prompt_lookup_min": NGRAM_PROMPT_LOOKUP_MIN,
            "prompt_lookup_max": NGRAM_PROMPT_LOOKUP_MAX,
        }
        # the acceptance counters (LLM.get_metrics) need the stat loggers
        kwargs["disable_log_stats"] = False
    return kwargs


def vllm_sampling_kwargs(args) -> dict:
    """``vllm.SamplingParams``: verl's sampling for the baseline arm (rollout.yaml + grpo_base.sh), ``n=1``
    per request because the prompts are already repeated."""
    return dict(
        n=1,
        temperature=args.temperature,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        ignore_eos=False,
        max_tokens=args.max_new_tokens,
        logprobs=0 if args.logprobs else None,  # verl's vLLMRollout asks for the sampled token's log-prob
        detokenize=False,
    )


def run_engine_loop(engine, params, prompts: Sequence[Sequence[int]], request_prefix: str, clock=time.perf_counter):
    """``LLM._run_engine`` with timestamps: add every request, ``step()`` until none is unfinished.

    Returns ``(token_ids, finish_reasons, finish_s, timeline, gen_s)`` in prompt
    order. ``engine`` is a vLLM ``LLMEngine`` (tests pass a stand-in with the
    same four methods); ``params`` must have ``output_kind=FINAL_ONLY``."""
    ids = [f"{request_prefix}-{i}" for i in range(len(prompts))]
    index = {rid: i for i, rid in enumerate(ids)}
    token_ids: list = [None] * len(prompts)
    reasons: list = [None] * len(prompts)
    finish_s: list = [None] * len(prompts)
    timeline: list[tuple[float, int]] = []
    start = clock()
    for rid, prompt in zip(ids, prompts):
        engine.add_request(rid, {"prompt_token_ids": list(prompt)}, params)
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = clock() - start
        for out in outputs:
            if not out.finished:
                continue
            i = index.get(out.request_id)
            if i is None:
                raise RuntimeError(f"vLLM returned an unknown request id {out.request_id!r}")
            completion = out.outputs[0]
            token_ids[i] = [int(t) for t in completion.token_ids]
            reasons[i] = str(completion.finish_reason)
            finish_s[i] = now
        timeline.append((now, int(engine.get_num_unfinished_requests())))
    gen_s = clock() - start
    missing = [ids[i] for i, t in enumerate(token_ids) if t is None]
    if missing:
        raise RuntimeError(f"vLLM finished without output for {len(missing)} requests, e.g. {missing[:3]}")
    return token_ids, reasons, finish_s, timeline, gen_s


def _spec_decode_counters(llm) -> dict | None:
    """vLLM V1's speculative-decoding counters (``LLM.get_metrics``), or None if unavailable."""
    try:
        found = {}
        for metric in llm.get_metrics():
            name = getattr(metric, "name", "")
            if "spec_decode" in name and hasattr(metric, "value"):
                found[name] = found.get(name, 0) + float(metric.value)
        return found
    except Exception:  # older vLLM, or stat logging off: recorded as missing, never fatal
        return None


class VllmArm:
    def __init__(self, args, arm: str, model_dir: str):
        # In-process engine core, as verl runs it (distributed_executor_backend="external_launcher").
        # vLLM 0.9's default forks an engine-core process, which fails with "Cannot re-initialize CUDA
        # in forked subprocess" once this process has touched CUDA, and would also let vLLM overlap
        # its scheduling with the GPU in a way the training rollout never does.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        self.arm = arm
        self.llm_kwargs = vllm_llm_kwargs(args, arm, model_dir)
        start = time.perf_counter()
        self.llm = LLM(**self.llm_kwargs)
        self.init_s = time.perf_counter() - start
        engine_cls = type(self.llm.llm_engine)
        self.info = {
            "engine_class": f"{engine_cls.__module__}.{engine_cls.__qualname__}",
            "engine_version": "V1" if engine_cls.__module__.startswith("vllm.v1.") else "V0",
            "llm_kwargs": self.llm_kwargs,
        }
        self._params_cls, self._final_only = SamplingParams, RequestOutputKind.FINAL_ONLY
        self.sampling_kwargs = vllm_sampling_kwargs(args)

    def _params(self, **overrides):
        params = self._params_cls(**{**self.sampling_kwargs, **overrides})
        params.output_kind = self._final_only
        return params

    def warmup(self, prompts) -> None:
        run_engine_loop(self.llm.llm_engine, self._params(max_tokens=WARMUP_MAX_NEW_TOKENS), prompts, "warmup")

    def generate(self, prompts, batch: int) -> BatchOutput:
        before = _spec_decode_counters(self.llm)
        token_ids, reasons, finish_s, timeline, gen_s = run_engine_loop(
            self.llm.llm_engine, self._params(), prompts, f"b{batch}"
        )
        after = _spec_decode_counters(self.llm)
        stats: dict = {"num_tokens": float(sum(map(len, token_ids)))}
        if before is not None and after is not None:
            delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
            stats["spec_decode"] = delta
            drafts = next((v for k, v in delta.items() if k.endswith("num_drafts")), None)
            accepted = next((v for k, v in delta.items() if k.endswith("num_accepted_tokens")), None)
            drafted = next((v for k, v in delta.items() if k.endswith("num_draft_tokens")), None)
            if drafts and accepted is not None:
                stats["accept_len_mean"] = accepted / drafts + 1.0  # same definition as SparseSpec's
            if drafted and accepted is not None:
                stats["accept_rate"] = accepted / drafted
        return BatchOutput(token_ids, reasons, gen_s, finish_s, timeline, stats)

    def close(self) -> None:
        self.llm = None


# ----------------------------------------------------------------------------
# SparseSpec / reference arms
# ----------------------------------------------------------------------------
def engine_opts(args, arm: str) -> dict:
    """Keyword arguments of ``common.build_engine`` for a SparseSpec / reference arm."""
    spec = ARMS[arm]
    opts = dict(
        mem_fraction=args.mem_fraction,
        max_batch_size=args.max_batch_size,
        spec_stride=args.spec_stride,
        budget_ratio=args.budget_ratio,
        num_min_budget=args.num_min_budget,
        kv_cache=spec["kv_cache"],
        cuda_graph=not args.no_cuda_graph,
        seed=args.engine_seed,
        dtype=args.dtype,
        device=args.device,
    )
    if spec["engine"] == "sparsespec":
        opts.update(
            admission=args.admission,
            async_cpu=args.async_cpu,
            cpu_offload_ratio=args.cpu_offload_ratio,
            expected_max_prompt_len=args.max_prompt_length,
            expected_max_new_tokens=args.max_new_tokens,
        )
    return opts


class EngineArm:
    def __init__(self, args, arm: str, model_dir: str):
        self.arm = arm
        self.args = args
        self.opts = engine_opts(args, arm)
        start = time.perf_counter()
        self.engine = common.build_engine(ARMS[arm]["engine"], model_dir, **self.opts)
        self.init_s = time.perf_counter() - start
        self.eos = common.eos_ids_from_checkpoint(model_dir)
        self.info = {"engine_class": type(self.engine).__name__, "engine_opts": self.opts}
        if hasattr(self.engine, "memory_report"):
            self.info["memory_report"] = self.engine.memory_report()

    def _generate(self, prompts, max_new_tokens: int):
        return self.engine.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=self.args.temperature,
            eos_token_ids=self.eos,
            return_logprobs=self.args.logprobs,
        )

    def warmup(self, prompts) -> None:
        self._generate(prompts, WARMUP_MAX_NEW_TOKENS)

    def generate(self, prompts, batch: int) -> BatchOutput:
        start = time.perf_counter()
        result = self._generate(prompts, self.args.max_new_tokens)
        gen_s = time.perf_counter() - start
        timeline = getattr(self.engine, "last_timeline", None)
        if timeline is not None and any(t is None for t in timeline["finish_s"]):
            common.log("[replay] the engine's timeline misses finish times; no long-tail metrics for this batch")
            timeline = None
        return BatchOutput(
            token_ids=[list(t) for t in result.token_ids],
            finish_reasons=list(result.finish_reasons),
            gen_s=gen_s,
            finish_s=None if timeline is None else list(timeline["finish_s"]),
            timeline=None if timeline is None else [list(p) for p in timeline["iters"]],
            engine_stats=dict(result.stats),
        )

    def close(self) -> None:
        self.engine.close()


def build_arm(args, arm: str, model_dir: str):
    return VllmArm(args, arm, model_dir) if ARMS[arm]["engine"] == "vllm" else EngineArm(args, arm, model_dir)


# ----------------------------------------------------------------------------
# run bookkeeping
# ----------------------------------------------------------------------------
def run_name(args) -> str:
    """File name of a run, unique within its tag for everything the experiments vary."""
    name = f"step{args.step}_{args.arm}_T{args.temperature:g}_L{args.max_new_tokens}"
    spec = ARMS[args.arm]
    if spec["engine"] == "vllm":
        if spec["speculation"] == "ngram":
            name += f"_k{args.ngram_tokens}"
        if args.vllm_cuda_graph:
            name += "_graph"
    else:
        name += f"_k{args.spec_stride}_b{args.budget_ratio:g}"
        if args.no_cuda_graph:
            name += "_nograph"
        if args.admission != "worst_case":
            name += f"_{args.admission}"
        if args.async_cpu:
            name += "_async"
    return name


def run_config(args, model_dir: str) -> dict:
    """Everything that defines a run (a resumed run must match it, ``num_batches`` aside)."""
    return {
        "arm": args.arm,
        "engine": ARMS[args.arm]["engine"],
        "tag": args.tag,
        "ckpt": args.ckpt,
        "model_dir": model_dir,
        "step": args.step,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "max_prompt_length": args.max_prompt_length,
        "num_prompts": args.num_prompts,
        "n": args.n,
        "prompt_seed": args.prompt_seed,
        "data": os.path.abspath(os.path.expanduser(args.data or common.DEFAULT_TRAIN_PARQUET)),
        "mem_fraction": args.mem_fraction,
        "max_batch_size": args.max_batch_size,
        "spec_stride": args.spec_stride,
        "budget_ratio": args.budget_ratio,
        "num_min_budget": args.num_min_budget,
        "kv_cache": ARMS[args.arm].get("kv_cache"),
        "admission": args.admission,
        "async_cpu": bool(args.async_cpu) if ARMS[args.arm]["engine"] == "sparsespec" else None,
        "cpu_offload_ratio": args.cpu_offload_ratio,
        "cuda_graph": (not args.no_cuda_graph) if ARMS[args.arm]["engine"] != "vllm" else None,
        "vllm_enforce_eager": (
            (ARMS[args.arm]["enforce_eager"] and not args.vllm_cuda_graph)
            if ARMS[args.arm]["engine"] == "vllm"
            else None
        ),
        "ngram_tokens": args.ngram_tokens if ARMS[args.arm].get("speculation") == "ngram" else None,
        "logprobs": args.logprobs,
        "engine_seed": args.engine_seed,
        "dtype": args.dtype,
    }


def _comparable(config: dict) -> dict:
    return {k: v for k, v in config.items() if k != "num_batches"}


def load_existing(path: str, config: dict, force: bool) -> dict | None:
    """A previous result with the same config, to resume from; None to start over."""
    import json

    if force or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            previous = json.load(f)
    except (OSError, ValueError) as exc:
        common.log(f"[replay] {path} is unreadable ({exc}); starting over")
        return None
    if previous.get("kind") != RESULT_KIND or previous.get("format") != RESULT_FORMAT:
        common.log(f"[replay] {path} is not a format-{RESULT_FORMAT} replay result; starting over")
        return None
    if _comparable(common._jsonable(previous.get("config", {}))) != _comparable(common._jsonable(config)):
        common.log(f"[replay] {path} was written with a different config; starting over (pass --force to silence)")
        return None
    return previous


def write_atomic(path: str, record: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    common.write_json(tmp, record)
    os.replace(tmp, path)


def package_versions() -> dict:
    from integration.gates import gate_b_vllm_greedy

    versions = gate_b_vllm_greedy.package_versions()
    try:
        from importlib import metadata

        versions["flashinfer"] = metadata.version("flashinfer-python")
    except Exception:
        versions["flashinfer"] = None
    return versions


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="HF checkpoint dir (merge_checkpoints.sh output) or hub id")
    parser.add_argument("--step", type=int, required=True, help="training step of the checkpoint (0 = base model)")
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--tag", default="adhoc", help="experiment the run belongs to (results subdirectory)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true", help="start over even if a matching result exists")

    batch = parser.add_argument_group("batch (defaults: one GRPO step of baseline/config/grpo_base.sh)")
    batch.add_argument("--data", default=None, help="train parquet (default: $DATA_DIR/math_l3to5_train.parquet)")
    batch.add_argument("--num-prompts", type=int, default=64, help="prompts per batch (data.train_batch_size)")
    batch.add_argument("--n", type=int, default=8, help="samples per prompt (rollout.n)")
    batch.add_argument("--num-batches", type=int, default=1, help="timed batches, disjoint prompts")
    batch.add_argument("--prompt-seed", type=int, default=0, help="shuffle seed of the training rows")
    batch.add_argument("--max-prompt-length", type=int, default=common.MAX_PROMPT_LENGTH)
    batch.add_argument("--max-new-tokens", type=int, default=8192, help="data.max_response_length")
    batch.add_argument("--temperature", type=float, default=1.0)
    batch.add_argument(
        "--no-logprobs",
        dest="logprobs",
        action="store_false",
        help="do not collect sampled-token log-probs (training collects them in both arms)",
    )
    batch.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up batch")

    engine = parser.add_argument_group("engine (defaults: the training config)")
    engine.add_argument("--device", default=common.default_device(), help="sparsespec / reference arms")
    engine.add_argument("--dtype", choices=sorted(common.DTYPES), default="bfloat16")
    engine.add_argument("--mem-fraction", type=float, default=0.45, help="rollout.gpu_memory_utilization")
    engine.add_argument("--engine-seed", type=int, default=0)
    engine.add_argument("--max-batch-size", type=int, default=64, help="sparsespec.max_batch_size")
    engine.add_argument("--spec-stride", type=int, default=8, help="draft length k (sparsespec arms)")
    engine.add_argument("--budget-ratio", type=float, default=0.05, help="draft KV budget (sparsespec arms)")
    engine.add_argument("--num-min-budget", type=int, default=128)
    engine.add_argument("--admission", choices=["worst_case", "host_guard"], default="worst_case")
    engine.add_argument(
        "--async-cpu", action="store_true",
        help="sparsespec arms: upstream's async CPU scheduling / delayed verification (default synchronous)",
    )  # fmt: skip
    engine.add_argument("--cpu-offload-ratio", type=float, default=1.5)
    engine.add_argument("--no-cuda-graph", action="store_true", help="sparsespec arms: run without CUDA graphs")
    engine.add_argument("--ngram-tokens", type=int, default=5, help="vllm_ngram: num_speculative_tokens")
    engine.add_argument("--vllm-cuda-graph", action="store_true", help="vllm arms: CUDA graphs even where eager")

    preflight = parser.add_argument_group("shared-GPU preflight")
    preflight.add_argument("--require-free-gb", type=float, default=None, help="default: engine share x total + 1")
    preflight.add_argument("--skip-preflight", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.num_batches < 1 or args.num_prompts < 1 or args.n < 1:
        raise SystemExit("--num-batches, --num-prompts and --n must be >= 1")
    if ARMS[args.arm]["engine"] == "vllm" and args.device != common.default_device():
        common.log("[replay] note: --device is ignored by the vllm arms (vLLM uses cuda:0)")

    model_dir = common.resolve_model_dir(args.ckpt)
    config = run_config(args, model_dir)
    out_path = os.path.join(os.path.abspath(os.path.expanduser(args.out_dir)), args.tag, run_name(args) + ".json")
    record = load_existing(out_path, config, args.force)
    if record is not None and record.get("complete") and len(record["batches"]) >= args.num_batches:
        common.log(f"[replay] {out_path} is complete ({len(record['batches'])} batches); nothing to do")
        return 0 if record.get("ok", True) else 1
    done = {b["batch"] for b in record["batches"]} if record else set()
    if record is None:
        record = {"kind": RESULT_KIND, "format": RESULT_FORMAT, "batches": [], "complete": False, "ok": True}
    record["config"] = dict(config, num_batches=args.num_batches)
    record["complete"] = False

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    data = load_replay_prompts(
        tokenizer, args.num_prompts * args.num_batches, args.data, args.prompt_seed, args.max_prompt_length
    )
    eos = set(common.eos_ids_from_checkpoint(model_dir))
    reward_fn = load_reward_fn()
    common.log(
        f"[replay] {args.arm} on {args.ckpt} (step {args.step}), tag {args.tag}: {args.num_batches} batch(es) of "
        f"{args.num_prompts} prompts x {args.n}, T={args.temperature:g}, max_new_tokens={args.max_new_tokens}; "
        f"prompts from {data['source']}; {len(done)} batch(es) already done -> {out_path}"
    )

    if torch_device_is_cuda(args) and not args.skip_preflight:
        record["preflight"] = common.gpu_preflight(
            args.require_free_gb, args.device if ARMS[args.arm]["engine"] != "vllm" else "cuda:0",
            share=args.mem_fraction, extra_gb=1.0,
        )  # fmt: skip
    record["environment"] = common.environment_info(args.device if ARMS[args.arm]["engine"] != "vllm" else None)
    record["versions"] = package_versions()

    arm = build_arm(args, args.arm, model_dir)
    record["engine_info"] = arm.info
    record["engine_init_s"] = arm.init_s
    try:
        if not args.no_warmup:
            arm.warmup(data["prompts"][:WARMUP_PROMPTS])
        for b in range(args.num_batches):
            if b in done:
                continue
            lo, hi = b * args.num_prompts, (b + 1) * args.num_prompts
            batch_prompts = common.repeat_interleave(data["prompts"][lo:hi], args.n)
            output = arm.generate(batch_prompts, b)
            problems = contract_problems(output, args.max_new_tokens, eos)
            samples = score_samples(
                tokenizer, reward_fn, b, data["rows"][lo:hi], data["ground_truths"][lo:hi], data["data_sources"][lo:hi],
                args.n, output, eos,
            )  # fmt: skip
            num_tokens = sum(len(t) for t in output.token_ids)
            entry = {
                "batch": b,
                "prompts_sha256": common.prompts_sha256(data["prompts"][lo:hi]),
                "rows": data["rows"][lo:hi],
                "num_sequences": len(batch_prompts),
                "gen_s": output.gen_s,
                "num_tokens": num_tokens,
                "tokens_per_s": num_tokens / output.gen_s if output.gen_s > 0 else None,
                "tail": metrics.tail_metrics(output.finish_s) if output.finish_s is not None else None,
                "unfinished_curve": (
                    metrics.unfinished_curve(output.finish_s, TIMELINE_POINTS) if output.finish_s is not None else None
                ),
                "timeline": None if output.timeline is None else metrics.downsample(output.timeline, TIMELINE_POINTS),
                "engine_stats": output.engine_stats,
                "reward_mean": sum(s["reward"] for s in samples) / len(samples),
                "truncation_rate": sum(s["finish_reason"] == "length" for s in samples) / len(samples),
                "problems": problems,
                "samples": samples,
            }
            record["batches"].append(entry)
            record["batches"].sort(key=lambda e: e["batch"])
            record["ok"] = record["ok"] and not problems
            write_atomic(out_path, record)
            tail = entry["tail"]
            common.log(
                f"[replay] batch {b}: {output.gen_s:.1f}s, {num_tokens} tokens ({entry['tokens_per_s']:.0f} tok/s), "
                f"reward {entry['reward_mean']:.3f}, truncated {entry['truncation_rate']:.3f}"
                + (f", long tail {tail['long_tail_s']:.1f}s" if tail else "")
                + (f", accept_len {output.engine_stats['accept_len_mean']:.2f}"
                   if output.engine_stats.get("accept_len_mean") else "")  # fmt: skip
                + (f"; {len(problems)} contract problem(s): {problems[:3]}" if problems else "")
            )
    finally:
        arm.close()
    record["complete"] = len(record["batches"]) >= args.num_batches
    write_atomic(out_path, record)
    common.log(f"[replay] {'complete' if record['complete'] else 'INCOMPLETE'}: {out_path}")
    return 0 if record["ok"] and record["complete"] else 1


def torch_device_is_cuda(args) -> bool:
    if ARMS[args.arm]["engine"] == "vllm":
        return True
    import torch

    return torch.device(args.device).type == "cuda"


if __name__ == "__main__":
    common.run_main(main, "[replay]")
