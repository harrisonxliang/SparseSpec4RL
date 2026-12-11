"""CPU tests of the replay harness (no GPU, no flashinfer, no vllm).

    PYTHONPATH=. python -m pytest replay/tests -q

``replay.rollout`` is run end to end with ``--arm reference`` on a tiny random
Qwen3 model and a tiny training parquet in the schema of
baseline/prepare_data.py; the vLLM driver loop is run against a stand-in
engine with the four methods it uses; the statistics are checked against
values computed by hand and against scipy; ``replay.analyze`` is run on
synthetic results whose speedups and distributions are known;
``replay/run_replay.sh`` is checked in DRY_RUN mode.

There is deliberately no ``__init__.py`` next to this file (same reason as
integration/gates/tests).
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integration.gates import common  # noqa: E402
from replay import analyze, metrics, rollout  # noqa: E402

VOCAB = 512
EOS_IDS = [VOCAB - 2, VOCAB - 1]
PAD_ID = VOCAB - 2


# ----------------------------------------------------------------------------
# tiny model, tokenizer, parquet (same construction as integration/gates/tests)
# ----------------------------------------------------------------------------
def _write_tiny_qwen3(path: Path, seed: int = 0) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        initializer_range=0.5,
        eos_token_id=EOS_IDS[1],
        pad_token_id=PAD_ID,
        bos_token_id=None,
    )
    rng_state = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        model = Qwen3ForCausalLM(config).to(torch.float32).eval()
    finally:
        torch.set_rng_state(rng_state)
    model.generation_config.eos_token_id = list(EOS_IDS)
    model.generation_config.pad_token_id = PAD_ID
    model.save_pretrained(str(path), safe_serialization=True)


def _write_tiny_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"w{i}": i for i in range(VOCAB - 8)}
    for offset, word in enumerate(["[UNK]", "user", "assistant", "<nl>", "<|im_start|>", "<spare>"]):
        vocab[word] = VOCAB - 8 + offset
    vocab["<|endoftext|>"] = EOS_IDS[0]
    vocab["<|im_end|>"] = EOS_IDS[1]
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    fast.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} <nl> {{ m['content'] }} <|im_end|> <nl> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant <nl> {% endif %}"
    )
    fast.save_pretrained(str(path))


@pytest.fixture(scope="session")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("replay")


@pytest.fixture(scope="session")
def tiny_dir(workdir) -> str:
    path = workdir / "tiny-qwen3"
    _write_tiny_qwen3(path)
    _write_tiny_tokenizer(path)
    return str(path)


@pytest.fixture(scope="session")
def parquet(workdir) -> str:
    """A training parquet in baseline/prepare_data.py's schema; ground truth of row i is w<i>."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    rng = random.Random(1)
    rows = []
    for i in range(40):
        problem = " ".join(f"w{rng.randrange(0, 400)}" for _ in range(rng.randrange(3, 30)))
        rows.append(
            {
                "data_source": "math_l3to5_train",
                "prompt": [{"role": "user", "content": problem}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": f"w{i}"},
                "extra_info": {"split": "train", "index": i, "level": "Level 3", "type": "x"},
            }
        )
    path = workdir / "math_l3to5_train.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


def _run(tiny_dir, parquet, out_dir, *extra) -> tuple[int, dict]:
    args = ["--ckpt", tiny_dir, "--step", "25", "--arm", "reference", "--tag", "unit", "--out-dir", str(out_dir),
            "--data", parquet, "--num-prompts", "3", "--n", "2", "--num-batches", "2", "--max-new-tokens", "6",
            "--device", "cpu", "--dtype", "float32", "--max-prompt-length", "200", *extra]  # fmt: skip
    status = rollout.main(args)
    files = list(Path(out_dir, "unit").glob("*.json"))
    assert len(files) == 1, files
    return status, json.loads(files[0].read_text())


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def test_tail_metrics_by_hand():
    finish = [10.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]  # 10 sequences
    tail = metrics.tail_metrics(finish)
    # t90 = f_ceil(0.9 * 10) = f_9 = 9; t50 = f_5 = 5; t100 = 10
    assert (tail["t50_s"], tail["t90_s"], tail["t100_s"]) == (5.0, 9.0, 10.0)
    assert tail["long_tail_s"] == 1.0 and tail["long_tail_frac"] == pytest.approx(0.1)
    assert metrics.tail_metrics([3.0])["long_tail_s"] == 0.0
    with pytest.raises(ValueError):
        metrics.tail_metrics([])
    with pytest.raises(ValueError):
        metrics.tail_metrics([1.0, float("nan")])


def test_unfinished_curve_and_downsample():
    curve = metrics.unfinished_curve([2.0, 1.0, 3.0])
    assert curve == [(0.0, 3), (1.0, 2), (2.0, 1), (3.0, 0)]
    long = metrics.unfinished_curve([float(i) for i in range(1000)], max_points=50)
    assert len(long) <= 50 and long[0] == (0.0, 1000) and long[-1] == (999.0, 0)
    assert metrics.downsample(list(range(10)), 20) == list(range(10))
    assert metrics.downsample(list(range(100)), 2) == [0, 99]


def test_two_proportion_test_matches_the_formula_and_scipy():
    result = metrics.two_proportion_test(60, 100, 45, 100)
    pooled = 105 / 200
    z = (0.6 - 0.45) / math.sqrt(pooled * (1 - pooled) * (2 / 100))
    assert result["z"] == pytest.approx(z)
    assert result["p"] == pytest.approx(math.erfc(abs(z) / math.sqrt(2)))
    assert result["ci95"][0] < 0.15 < result["ci95"][1]
    assert metrics.two_proportion_test(0, 10, 0, 20)["p"] == 1.0  # all zero: no evidence
    assert 0.0 < metrics.fisher_exact_p(60, 100, 45, 100) < 0.1
    with pytest.raises(ValueError):
        metrics.two_proportion_test(5, 4, 1, 4)


def test_paired_prompt_test():
    from scipy.stats import ttest_rel

    rng = random.Random(0)
    a = {f"p{i}": [float(rng.random() < 0.5) for _ in range(8)] for i in range(30)}
    b = {f"p{i}": [float(rng.random() < 0.5) for _ in range(8)] for i in range(30)}
    b["only_in_b"] = [1.0]
    result = metrics.paired_prompt_test(a, b)
    keys = sorted(a)
    expected = ttest_rel([sum(a[k]) / 8 for k in keys], [sum(b[k]) / 8 for k in keys])
    assert result["num_prompts"] == 30
    assert result["p"] == pytest.approx(float(expected.pvalue))
    same = metrics.paired_prompt_test(a, a)
    assert same["p"] == 1.0 and same["mean_diff"] == 0.0
    assert metrics.paired_prompt_test({"x": [1.0]}, {"y": [0.0]})["num_prompts"] == 0


def _samples(reward_p: float, mean_len: float, num_prompts: int, n: int, seed: int, limit: int = 4096) -> list:
    rng = random.Random(seed)
    out = []
    for prompt in range(num_prompts):
        for sample in range(n):
            length = min(limit, max(1, int(rng.expovariate(1.0 / mean_len))))
            out.append(
                {
                    "prompt_key": f"row{prompt}",
                    "sample": sample,
                    "reward": float(rng.random() < reward_p),
                    "response_len": length,
                    "finish_reason": "length" if length == limit else "stop",
                }
            )
    return out


def test_distribution_check_accepts_equal_and_rejects_shifted_distributions():
    same = metrics.distribution_check(_samples(0.4, 900, 64, 8, 1), _samples(0.4, 900, 64, 8, 2))
    p = metrics.check_p_values(same)
    assert min(v for v in p.values() if v is not None) > 1e-3, p
    shifted = metrics.distribution_check(_samples(0.6, 1800, 64, 8, 3), _samples(0.4, 900, 64, 8, 4))
    p = metrics.check_p_values(shifted)
    assert p["reward_z"] < 1e-6 and p["length_ks"] < 1e-6 and p["reward_paired"] < 1e-3
    assert shifted["num_samples"] == [512, 512]


# ----------------------------------------------------------------------------
# vLLM driver loop and arguments (no vllm import)
# ----------------------------------------------------------------------------
class FakeVllmEngine:
    """The four LLMEngine methods run_engine_loop uses; request i finishes after (i % 3) + 1 steps."""

    def __init__(self):
        self.pending: dict[str, list] = {}
        self.steps_left: dict[str, int] = {}
        self.added = []

    def add_request(self, request_id, prompt, params):
        self.added.append((request_id, prompt, params))
        self.pending[request_id] = list(prompt["prompt_token_ids"])
        self.steps_left[request_id] = int(request_id.split("-")[1]) % 3 + 1

    def has_unfinished_requests(self):
        return bool(self.pending)

    def get_num_unfinished_requests(self):
        return len(self.pending)

    def step(self):
        outs = []
        for rid in list(self.pending):
            self.steps_left[rid] -= 1
            if self.steps_left[rid] == 0:
                prompt = self.pending.pop(rid)
                completion = SimpleNamespace(token_ids=[prompt[0], EOS_IDS[0]], finish_reason="stop")
                outs.append(SimpleNamespace(request_id=rid, finished=True, outputs=[completion]))
            else:
                outs.append(SimpleNamespace(request_id=rid, finished=False, outputs=[]))
        return outs


def test_run_engine_loop_returns_prompt_order_and_finish_times():
    ticks = iter(range(100))
    engine = FakeVllmEngine()
    prompts = [[10 + i, 1, 2] for i in range(6)]
    tokens, reasons, finish_s, timeline, gen_s = rollout.run_engine_loop(
        engine, "params", prompts, "b0", clock=lambda: float(next(ticks))
    )
    assert [t[0] for t in tokens] == [10 + i for i in range(6)]
    assert reasons == ["stop"] * 6
    # clock: 0 = start, 1/2/3 = after steps 1/2/3; request i finishes at step (i % 3) + 1
    assert finish_s == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    assert timeline == [(1.0, 4), (2.0, 2), (3.0, 0)]
    assert gen_s == 4.0
    assert [a[0] for a in engine.added] == [f"b0-{i}" for i in range(6)] and engine.added[0][2] == "params"


def test_run_engine_loop_refuses_unknown_and_missing_requests():
    class Unknown(FakeVllmEngine):
        def step(self):
            self.pending.clear()
            return [SimpleNamespace(request_id="other", finished=True, outputs=[])]

    with pytest.raises(RuntimeError, match="unknown request id"):
        rollout.run_engine_loop(Unknown(), None, [[1]], "b0")

    class Lost(FakeVllmEngine):
        def step(self):
            self.pending.clear()
            return []

    with pytest.raises(RuntimeError, match="without output"):
        rollout.run_engine_loop(Lost(), None, [[1]], "b0")


def _args(**overrides):
    args = rollout.build_parser().parse_args(["--ckpt", "x", "--step", "0", "--arm", "vllm"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_vllm_kwargs_follow_the_baseline_and_the_arm():
    base = rollout.vllm_llm_kwargs(_args(), "vllm", "/m")
    assert base["enforce_eager"] is True and base["enable_prefix_caching"] is True
    assert base["max_model_len"] == common.MAX_PROMPT_LENGTH + 8192
    assert base["max_num_batched_tokens"] == 10240 and base["gpu_memory_utilization"] == 0.45
    assert "speculative_config" not in base
    graph = rollout.vllm_llm_kwargs(_args(), "vllm_graph", "/m")
    assert graph["enforce_eager"] is False and {k: v for k, v in graph.items() if k != "enforce_eager"} == {
        k: v for k, v in base.items() if k != "enforce_eager"
    }
    ngram = rollout.vllm_llm_kwargs(_args(ngram_tokens=4), "vllm_ngram", "/m")
    assert ngram["speculative_config"] == {
        "method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 1, "prompt_lookup_max": 7
    }  # fmt: skip
    assert ngram["disable_log_stats"] is False and ngram["enforce_eager"] is True
    short = rollout.vllm_llm_kwargs(_args(max_new_tokens=4096), "vllm", "/m")
    assert short["max_model_len"] == common.MAX_PROMPT_LENGTH + 4096
    sampling = rollout.vllm_sampling_kwargs(_args(temperature=0.65))
    assert sampling["temperature"] == 0.65 and sampling["n"] == 1 and sampling["logprobs"] == 0
    assert (sampling["top_p"], sampling["top_k"], sampling["max_tokens"]) == (1.0, -1, 8192)
    assert rollout.vllm_sampling_kwargs(_args(logprobs=False))["logprobs"] is None


def test_engine_opts_and_run_names():
    opts = rollout.engine_opts(_args(arm="sparsespec_streaming", spec_stride=12), "sparsespec_streaming")
    assert opts["kv_cache"] == "streaming" and opts["spec_stride"] == 12
    assert opts["expected_max_new_tokens"] == 8192 and opts["admission"] == "worst_case"
    assert rollout.engine_opts(_args(arm="sparsespec"), "sparsespec")["kv_cache"] == "pillar"
    assert "admission" not in rollout.engine_opts(_args(arm="reference"), "reference")
    names = {
        rollout.run_name(_args(arm=arm, **kw))
        for arm, kw in [("vllm", {}), ("vllm_graph", {}), ("vllm_ngram", {}), ("sparsespec", {}),
                        ("sparsespec", {"spec_stride": 4}), ("sparsespec", {"temperature": 0.65}),
                        ("sparsespec_streaming", {}), ("sparsespec", {"max_new_tokens": 4096}),
                        ("sparsespec", {"admission": "host_guard"})]  # fmt: skip
    }
    assert len(names) == 9  # every configuration the experiments vary gets its own file


def test_every_arm_maps_to_a_known_engine():
    assert rollout.BASELINE_ARM in rollout.ARMS
    for name, spec in rollout.ARMS.items():
        assert spec["engine"] in ("vllm", "sparsespec", "reference"), name
        if spec["engine"] != "vllm":
            assert spec["kv_cache"] in ("pillar", "streaming"), name
    assert set(analyze.ARM_COLORS) == set(rollout.ARMS) == set(analyze.ARM_LABELS)


def test_reward_is_the_training_reward():
    reward = rollout.load_reward_fn()
    assert reward("math_l3to5_train", "so the answer is \\boxed{4}", "4") == 1.0
    assert reward("math_l3to5_train", "so the answer is \\boxed{5}", "4") == 0.0
    assert reward("math_l3to5_train", "no boxed answer", "4") == 0.0


def test_contract_problems():
    ok = rollout.BatchOutput([[1, EOS_IDS[0]], [1, 2, 3]], ["stop", "length"], 1.0, [0.5, 1.0], None, {})
    assert rollout.contract_problems(ok, 3, set(EOS_IDS)) == []
    bad = rollout.BatchOutput([[], [1, 2], [1, 2], [1, 2, 3, 4]], ["stop", "stop", "length", "length"], 1.0,
                              [0.1], None, {})  # fmt: skip
    problems = rollout.contract_problems(bad, 3, set(EOS_IDS))
    assert len(problems) == 5, problems


# ----------------------------------------------------------------------------
# end to end on CPU (reference engine)
# ----------------------------------------------------------------------------
def test_rollout_end_to_end_with_the_reference_engine(tiny_dir, parquet, tmp_path):
    status, record = _run(tiny_dir, parquet, tmp_path)
    assert status == 0, record.get("batches", [{}])[0].get("problems")
    assert record["kind"] == rollout.RESULT_KIND and record["complete"] and record["ok"]
    assert record["config"]["arm"] == "reference" and record["config"]["num_batches"] == 2
    batches = record["batches"]
    assert [b["batch"] for b in batches] == [0, 1]
    assert len({b["prompts_sha256"] for b in batches}) == 2  # disjoint prompts
    assert not set(batches[0]["rows"]) & set(batches[1]["rows"])
    for b in batches:
        assert b["num_sequences"] == 6 and len(b["samples"]) == 6
        assert b["num_tokens"] == sum(s["response_len"] for s in b["samples"])
        assert all(1 <= s["response_len"] <= 6 for s in b["samples"])
        assert all(s["reward"] in (0.0, 1.0) for s in b["samples"])
        # interleaved like verl: samples 0, 1 of a prompt are adjacent and share the prompt key
        assert [s["sample"] for s in b["samples"]] == [0, 1, 0, 1, 0, 1]
        assert b["samples"][0]["prompt_key"] == b["samples"][1]["prompt_key"] == f"row{b['rows'][0]}"
        assert b["gen_s"] > 0 and b["tokens_per_s"] > 0
        assert b["tail"] is None  # the reference engine has no per-sequence timeline
        assert b["engine_stats"]["num_requests"] == 6.0
    assert record["environment"]["torch"] == torch.__version__


def test_rollout_resumes_and_skips_a_complete_run(tiny_dir, parquet, tmp_path):
    status, first = _run(tiny_dir, parquet, tmp_path)
    assert status == 0
    path = next(Path(tmp_path, "unit").glob("*.json"))
    # drop batch 1 as if the run had crashed after batch 0: the rerun redoes only batch 1
    first["batches"] = first["batches"][:1]
    first["complete"] = False
    path.write_text(json.dumps(first))
    status, resumed = _run(tiny_dir, parquet, tmp_path)
    assert status == 0 and resumed["complete"]
    assert resumed["batches"][0]["gen_s"] == first["batches"][0]["gen_s"]  # kept, not regenerated
    mtime = path.stat().st_mtime_ns
    assert _run(tiny_dir, parquet, tmp_path)[0] == 0
    assert path.stat().st_mtime_ns == mtime  # complete: nothing rewritten
    # a different config starts over
    status, other = _run(tiny_dir, parquet, tmp_path, "--engine-seed", "1")
    assert status == 0 and other["config"]["engine_seed"] == 1


def test_rollout_refuses_a_missing_parquet(tiny_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        rollout.main(["--ckpt", tiny_dir, "--step", "0", "--arm", "reference", "--out-dir", str(tmp_path),
                      "--data", str(tmp_path / "missing.parquet"), "--device", "cpu"])  # fmt: skip


def test_prompts_are_the_gates_prompts(tiny_dir, parquet):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_dir)
    data = rollout.load_replay_prompts(tokenizer, 5, parquet, seed=3, max_prompt_length=200)
    assert data["prompts"] == common.load_math_prompts(tokenizer, 5, data_path=parquet, seed=3, max_prompt_length=200)
    assert data["ground_truths"] == [f"w{row}" for row in data["rows"]]


# ----------------------------------------------------------------------------
# analysis on synthetic results
# ----------------------------------------------------------------------------
def _fake_run(results, tag, step, arm, gen_s, *, accept=None, reward_p=0.4, mean_len=900, seed=0, temperature=1.0,
              k=None, max_new_tokens=8192, batches=2):  # fmt: skip
    engine = rollout.ARMS[arm]["engine"]
    config = {"arm": arm, "engine": engine, "tag": tag, "step": step, "temperature": temperature,
              "max_new_tokens": max_new_tokens, "prompt_seed": 0, "num_prompts": 64, "n": 8,
              "spec_stride": k if engine != "vllm" else 8, "ngram_tokens": k if arm == "vllm_ngram" else None,
              "kv_cache": rollout.ARMS[arm].get("kv_cache")}  # fmt: skip
    entries = []
    for b in range(batches):
        samples = _samples(reward_p, mean_len, 64, 8, seed * 100 + b, limit=max_new_tokens)
        rng = random.Random(b)
        finish = sorted(rng.uniform(0, gen_s) for _ in range(512))
        entries.append(
            {"batch": b, "prompts_sha256": f"{tag}-{step}-{temperature}-{max_new_tokens}-{b}", "num_sequences": 512,
             "gen_s": gen_s, "num_tokens": sum(s["response_len"] for s in samples),
             "tail": metrics.tail_metrics(finish), "unfinished_curve": metrics.unfinished_curve(finish, 50),
             "engine_stats": {"accept_len_mean": accept} if accept else {},
             "reward_mean": sum(s["reward"] for s in samples) / 512,
             "truncation_rate": sum(s["finish_reason"] == "length" for s in samples) / 512,
             "problems": [], "samples": samples}  # fmt: skip
        )
    record = {"kind": rollout.RESULT_KIND, "format": rollout.RESULT_FORMAT, "config": config, "batches": entries,
              "complete": True, "ok": True}  # fmt: skip
    name = f"step{step}_{arm}_T{temperature:g}_L{max_new_tokens}_k{k}.json"
    common.write_json(os.path.join(results, tag, name), record)


def test_analyze_speedups_tests_and_figures(tmp_path):
    results = str(tmp_path)
    for step in (0, 50):
        _fake_run(results, "headline", step, "vllm", 100.0, seed=1)
        _fake_run(results, "headline", step, "vllm_graph", 80.0, seed=2)
        _fake_run(results, "headline", step, "vllm_ngram", 90.0, k=5, accept=1.8, seed=3)
        _fake_run(results, "headline", step, "sparsespec", 50.0, k=8, accept=5.5, seed=4)
    # a broken engine: different reward and lengths
    _fake_run(results, "ablation", 50, "vllm", 100.0, seed=5)
    _fake_run(results, "ablation", 50, "sparsespec_streaming", 70.0, k=8, accept=3.0, reward_p=0.7, mean_len=2000,
              seed=6)  # fmt: skip
    for temperature in (0.65, 1.0):
        _fake_run(results, "sampling", 50, "vllm", 100.0, temperature=temperature, batches=1, seed=7)
        for k, accept in ((4, 3.5), (8, 5.0), (12, 6.0)):
            _fake_run(results, "sampling", 50, "sparsespec", 100.0 / (1 + k / 10), temperature=temperature, k=k,
                      accept=accept, batches=1, seed=8)  # fmt: skip
    for length in (4096, 8192):
        _fake_run(results, "length", 50, "vllm", 100.0, max_new_tokens=length, batches=1, seed=9)
        _fake_run(results, "length", 50, "sparsespec", 100.0 / (1 + length / 8192), k=8, max_new_tokens=length,
                  batches=1, seed=10)  # fmt: skip

    summary = analyze.analyze(results)
    by = {(r["tag"], r["step"], r["arm"], r["temperature"], r["max_new_tokens"], r["k"]): r for r in summary["runs"]}
    assert by[("headline", 50, "sparsespec", 1.0, 8192, 8)]["speedup"] == pytest.approx(2.0)
    assert by[("headline", 0, "vllm_graph", 1.0, 8192, None)]["speedup"] == pytest.approx(1.25)
    assert by[("headline", 0, "vllm", 1.0, 8192, None)]["speedup"] == 1.0  # the baseline against itself
    assert by[("sampling", 50, "sparsespec", 0.65, 8192, 12)]["speedup"] == pytest.approx(2.2)
    assert by[("length", 50, "sparsespec", 1.0, 4096, 8)]["speedup"] == pytest.approx(1.5)
    assert by[("headline", 50, "sparsespec", 1.0, 8192, 8)]["accept_len_mean"] == pytest.approx(5.5)

    # equal distributions pass; the broken ablation arm is rejected
    rejected = {(x["tag"], x["arm"]) for x in summary["verdict"]["rejections"]}
    assert rejected == {("ablation", "sparsespec_streaming")}, summary["verdict"]
    assert summary["verdict"]["control_rejections"] == []

    text = Path(results, "summary.md").read_text()
    for heading in (
        "Headline",
        "Response length",
        "Sampling sensitivity",
        "Ablation",
        "Distribution check",
        "All runs",
    ):
        assert heading in text
    assert "2.00x" in text and "sparsespec_streaming" in text
    json.loads(Path(results, "summary.json").read_text())
    if summary["figures"]:  # matplotlib installed
        names = {os.path.basename(p) for p in summary["figures"]}
        assert {"speedup_vs_step.png", "unfinished_vs_time.png", "sampling_accept_len.png",
                "sampling_speedup.png", "length_speedup.png"} <= names  # fmt: skip
        assert all(os.path.getsize(p) > 1000 for p in summary["figures"])


def test_analyze_ignores_runs_without_a_matching_baseline(tmp_path):
    results = str(tmp_path)
    _fake_run(results, "headline", 25, "sparsespec", 50.0, k=8)
    summary = analyze.analyze(results, figures=False)
    assert summary["runs"][0]["speedup"] is None and summary["distribution"] == []
    assert "without a vLLM baseline" in Path(results, "summary.md").read_text()
    assert analyze.main(["--results-dir", str(tmp_path / "empty"), "--no-figures"]) == 1


# ----------------------------------------------------------------------------
# run_replay.sh
# ----------------------------------------------------------------------------
def _dry_run(tmp_path, **env) -> str:
    full = dict(os.environ, DRY_RUN="1", CKPT_ROOT=str(tmp_path / "ckpts"), DATA_DIR=str(tmp_path / "data"),
                RESULTS_DIR=str(tmp_path / "results"), LOG_DIR=str(tmp_path / "logs"), **env)  # fmt: skip
    proc = subprocess.run(["bash", str(REPO_ROOT / "replay" / "run_replay.sh")], env=full, capture_output=True,
                          text=True, timeout=60)  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_run_replay_dry_run_plans_every_experiment(tmp_path):
    out = _dry_run(tmp_path)
    runs = [line for line in out.splitlines() if "replay.rollout" in line]
    # headline 5 steps x 4 arms + length 2 x 2 + sampling 2 x (1 + 3) + ablation 3
    assert len(runs) == 20 + 4 + 8 + 3, out
    assert "35 runs planned" in out
    for line in runs:
        env = "verl-baseline" if " --arm vllm" in line else "verl-sparsespec"
        assert line.startswith(f"[replay] [{env}]"), line
        if "--arm sparsespec" in line:
            assert "--admission worst_case" in line
        # vLLM 0.9.1 disables n-gram speculation when log-probs are requested
        assert ("--no-logprobs" in line) == ("--arm vllm_ngram" in line), line
    assert sum("--arm sparsespec_streaming" in line for line in runs) == 1
    assert any("--step 0 " in line and "Qwen/Qwen3-0.6B" in line for line in runs)
    assert any(str(tmp_path / "ckpts" / "vllm_baseline_seed0" / "hf" / "global_step_100") in line for line in runs)
    sweep = [line for line in runs if "--tag headline" not in line]
    assert sweep and all("--step 100 " in line for line in sweep)


def test_run_replay_dry_run_options_and_refusals(tmp_path):
    out = _dry_run(tmp_path, EXPERIMENTS="sampling", STEPS="25 50", SWEEP_STEP="25", SPARSESPEC_ADMISSION="host_guard")
    runs = [line for line in out.splitlines() if "replay.rollout" in line]
    assert len(runs) == 8 and all("--step 25 " in line for line in runs)
    assert all("--admission host_guard" in line for line in runs if "--arm sparsespec" in line)
    assert {"--spec-stride 4", "--spec-stride 8", "--spec-stride 12"} <= {
        part for line in runs for part in ("--spec-stride 4", "--spec-stride 8", "--spec-stride 12") if part in line
    }
    for bad in ({"EXPERIMENTS": "bogus"}, {"SPARSESPEC_ADMISSION": "sometimes"}):
        full = dict(os.environ, DRY_RUN="1", LOG_DIR=str(tmp_path / "l"), RESULTS_DIR=str(tmp_path / "r"), **bad)
        proc = subprocess.run(["bash", str(REPO_ROOT / "replay" / "run_replay.sh")], env=full, capture_output=True,
                              text=True, timeout=60)  # fmt: skip
        assert proc.returncode == 2, proc.stdout + proc.stderr
