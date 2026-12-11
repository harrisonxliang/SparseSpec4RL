#!/usr/bin/env bash
# Rollout replay experiments (proposal section 3.3, Table 1) on the saved
# checkpoints of a training run, then the analysis.
#
# Usage (A100 box, inside tmux; no conda env needs to be active):
#   bash replay/run_replay.sh                                  # every experiment, every checkpoint
#   EXPERIMENTS=headline STEPS="25 100" bash replay/run_replay.sh
#   DRY_RUN=1 bash replay/run_replay.sh                        # print the runs and their envs, run nothing
#
# Experiments (EXPERIMENTS, default all four):
#   headline   vllm vllm_graph vllm_ngram sparsespec on every step of STEPS, HEADLINE_BATCHES (4) batches
#              each: the headline speedup, the speculative baseline and the distribution check
#              (4 x 512 = 2048 samples per arm and checkpoint)
#   length     max response length 4096 and 8192; vllm, sparsespec; on SWEEP_STEP
#   sampling   temperature 0.65 / 1.0 x k 4 / 8 / 12 for sparsespec, vllm at each temperature; on SWEEP_STEP
#   ablation   sparsespec (PillarAttn) vs sparsespec_streaming (fixed window), vllm; on SWEEP_STEP.
#              First runs the GPU engine tests with the streaming cache (ABLATION_GPU_TEST=1); the
#              ablation is skipped if they fail.
#
# Every run is one process (`python -m replay.rollout`): vllm arms in BASELINE_ENV (stock vLLM 0.9.1),
# sparsespec arms in SPARSESPEC_ENV. A finished run is not repeated (rerun the script after a crash and it
# continues where it stopped); FORCE=1 starts every run over. A failed run is reported and the script goes on.
#
# Environment (defaults in parentheses):
#   EXP_NAME          run whose checkpoints are replayed                      (vllm_baseline_seed0)
#   STEPS             checkpoints; 0 = the base model $MODEL_PATH                (0 25 50 75 100)
#   SWEEP_STEP        checkpoint of the length / sampling / ablation sweeps     (last of STEPS)
#   HEADLINE_ARMS     arms of the headline experiment            (vllm vllm_graph vllm_ngram sparsespec)
#   HEADLINE_BATCHES  timed batches per headline run                            (4)
#   SWEEP_BATCHES     timed batches per sweep run                               (1)
#   SPARSESPEC_ADMISSION  worst_case | host_guard: use the mode of the real SparseSpec run (worst_case)
#   SPARSESPEC_ASYNC      1 = sparsespec arms use async CPU scheduling (--async-cpu)    (0)
#   BASELINE_ENV / SPARSESPEC_ENV   conda envs                          (verl-baseline / verl-sparsespec)
#   RESULTS_DIR       where results go                                        (<repo>/replay/results)
#   EXTRA_ARGS        appended to every replay.rollout command line (e.g. "--skip-preflight")
#
# Produces:
#   replay/results/<experiment>/<run>.json        one file per run (see replay/rollout.py)
#   replay/results/summary.md, summary.json, figures/*.png   (python -m replay.analyze)
#   replay/logs/<experiment>__<run>.log            one log per run
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
export REPO_ROOT
source "$REPO_ROOT/baseline/config/grpo_base.sh"

EXP_NAME=${EXP_NAME:-vllm_baseline_seed0}
STEPS=${STEPS:-0 25 50 75 100}
EXPERIMENTS=${EXPERIMENTS:-headline length sampling ablation}
HEADLINE_ARMS=${HEADLINE_ARMS:-vllm vllm_graph vllm_ngram sparsespec}
HEADLINE_BATCHES=${HEADLINE_BATCHES:-4}
SWEEP_BATCHES=${SWEEP_BATCHES:-1}
SPARSESPEC_ADMISSION=${SPARSESPEC_ADMISSION:-worst_case}
SPARSESPEC_ASYNC=${SPARSESPEC_ASYNC:-0}
BASELINE_ENV=${BASELINE_ENV:-verl-baseline}
SPARSESPEC_ENV=${SPARSESPEC_ENV:-verl-sparsespec}
RESULTS_DIR=${RESULTS_DIR:-$REPO_ROOT/replay/results}
LOG_DIR=${LOG_DIR:-$REPO_ROOT/replay/logs}
CONDA_BIN=${CONDA_BIN:-conda}
EXTRA_ARGS=${EXTRA_ARGS:-}
ABLATION_GPU_TEST=${ABLATION_GPU_TEST:-1}
DRY_RUN=${DRY_RUN:-0}
FORCE=${FORCE:-0}

last_step=""
for s in $STEPS; do last_step=$s; done
SWEEP_STEP=${SWEEP_STEP:-$last_step}

case "$SPARSESPEC_ADMISSION" in
    worst_case|host_guard) ;;
    *) echo "[replay] SPARSESPEC_ADMISSION must be worst_case or host_guard, got '$SPARSESPEC_ADMISSION'" >&2; exit 2 ;;
esac
for e in $EXPERIMENTS; do
    case "$e" in
        headline|length|sampling|ablation) ;;
        *) echo "[replay] unknown experiment '$e' (expected: headline length sampling ablation)" >&2; exit 2 ;;
    esac
done
if [ "$DRY_RUN" != "1" ]; then
    command -v "$CONDA_BIN" >/dev/null 2>&1 || { echo "[replay] '$CONDA_BIN' not found (set CONDA_BIN)" >&2; exit 2; }
fi
mkdir -p "$RESULTS_DIR" "$LOG_DIR"

NUM_RUNS=0
NUM_FAILED=0
FAILED_RUNS=""

ckpt_for_step() {  # ckpt_for_step <step>: prints the checkpoint path, or nothing if it is missing
    local step=$1 dir
    if [ "$step" = "0" ]; then
        echo "$MODEL_PATH"
        return 0
    fi
    dir="$CKPT_ROOT/$EXP_NAME/hf/global_step_$step"
    if [ -d "$dir" ] || [ "$DRY_RUN" = "1" ]; then
        echo "$dir"
    fi
}

env_for_arm() {  # env_for_arm <arm>
    case "$1" in
        vllm*) echo "$BASELINE_ENV" ;;
        *) echo "$SPARSESPEC_ENV" ;;
    esac
}

in_env() {  # in_env <env> <command...>: run inside a conda env with the repo on PYTHONPATH
    local envname=$1
    shift
    "$CONDA_BIN" run --no-capture-output -n "$envname" env PYTHONPATH="$REPO_ROOT" CKPT_ROOT="$CKPT_ROOT" \
        DATA_DIR="$DATA_DIR" MODEL_PATH="$MODEL_PATH" "$@"
}

# replay <experiment> <step> <arm> [replay.rollout args...]
replay() {
    local tag=$1 step=$2 arm=$3
    shift 3
    local ckpt envname label log
    ckpt=$(ckpt_for_step "$step")
    if [ -z "$ckpt" ]; then
        echo "[replay] SKIP $tag step $step $arm: no checkpoint at $CKPT_ROOT/$EXP_NAME/hf/global_step_$step"
        return 0
    fi
    envname=$(env_for_arm "$arm")
    label="${tag}__step${step}_${arm}$(printf '_%s' "$@" | tr -c 'A-Za-z0-9._=-' '_')"
    log="$LOG_DIR/$label.log"
    local -a cmd=(python -m replay.rollout --ckpt "$ckpt" --step "$step" --arm "$arm" --tag "$tag"
        --out-dir "$RESULTS_DIR" "$@")
    case "$arm" in
        sparsespec*) cmd+=(--admission "$SPARSESPEC_ADMISSION")
            [ "$SPARSESPEC_ASYNC" = "1" ] && cmd+=(--async-cpu) ;;
        # vLLM 0.9.1 turns speculative decoding off for requests that ask for log-probs
        # (v1/spec_decode/utils.py), so with them on this arm silently runs as plain vLLM.
        vllm_ngram*) cmd+=(--no-logprobs) ;;
    esac
    [ "$FORCE" = "1" ] && cmd+=(--force)
    # shellcheck disable=SC2206  # EXTRA_ARGS is a word list on purpose
    [ -n "$EXTRA_ARGS" ] && cmd+=($EXTRA_ARGS)
    NUM_RUNS=$((NUM_RUNS + 1))
    if [ "$DRY_RUN" = "1" ]; then
        printf '[replay] [%s]' "$envname"
        printf ' %q' "${cmd[@]}"
        printf '\n'
        return 0
    fi
    echo "[replay] $(date -u '+%H:%M:%S') run $NUM_RUNS: $tag step $step $arm $* (env $envname, log $log)"
    set +e
    (cd "$REPO_ROOT" && in_env "$envname" "${cmd[@]}") >>"$log" 2>&1
    local status=$?
    set -e
    tail -n 2 "$log" | sed 's/^/[replay]   /'
    if [ "$status" -ne 0 ]; then
        NUM_FAILED=$((NUM_FAILED + 1))
        FAILED_RUNS="$FAILED_RUNS
  $label (exit $status, log $log)"
        echo "[replay] FAILED (exit $status): $label; continuing"
    fi
}

run_headline() {
    local step arm
    for step in $STEPS; do
        for arm in $HEADLINE_ARMS; do
            replay headline "$step" "$arm" --num-batches "$HEADLINE_BATCHES"
        done
    done
}

run_length() {
    local length arm
    for length in 4096 8192; do
        for arm in vllm sparsespec; do
            replay length "$SWEEP_STEP" "$arm" --num-batches "$SWEEP_BATCHES" --max-new-tokens "$length"
        done
    done
}

run_sampling() {
    local temp k
    for temp in 0.65 1.0; do
        replay sampling "$SWEEP_STEP" vllm --num-batches "$SWEEP_BATCHES" --temperature "$temp"
        for k in 4 8 12; do
            replay sampling "$SWEEP_STEP" sparsespec --num-batches "$SWEEP_BATCHES" --temperature "$temp" \
                --spec-stride "$k"
        done
    done
}

run_ablation() {
    if [ "$ABLATION_GPU_TEST" = "1" ] && [ "$DRY_RUN" != "1" ]; then
        local log="$LOG_DIR/ablation__gpu_tests_streaming.log"
        echo "[replay] $(date -u '+%H:%M:%S') GPU engine tests with the streaming cache (log $log)"
        set +e
        (cd "$REPO_ROOT" && in_env "$SPARSESPEC_ENV" env SPARSESPEC_TEST_KV_CACHE=streaming \
            python -m pytest serve/rl/tests/test_engine_gpu.py -v -s --log-cli-level=INFO) >>"$log" 2>&1
        local status=$?
        set -e
        tail -n 3 "$log" | sed 's/^/[replay]   /'
        if [ "$status" -ne 0 ]; then
            NUM_FAILED=$((NUM_FAILED + 1))
            FAILED_RUNS="$FAILED_RUNS
  ablation GPU tests with kv_cache=streaming (exit $status, log $log): ablation skipped"
            echo "[replay] the streaming engine failed its GPU tests: ablation SKIPPED"
            return 0
        fi
    fi
    local arm
    for arm in vllm sparsespec sparsespec_streaming; do
        replay ablation "$SWEEP_STEP" "$arm" --num-batches "$SWEEP_BATCHES"
    done
}

echo "[replay] checkpoints of $EXP_NAME at steps: $STEPS (sweeps on step $SWEEP_STEP); experiments: $EXPERIMENTS"
echo "[replay] envs: vllm arms $BASELINE_ENV, sparsespec arms $SPARSESPEC_ENV; admission $SPARSESPEC_ADMISSION"
for e in $EXPERIMENTS; do
    "run_$e"
done

if [ "$DRY_RUN" = "1" ]; then
    echo "[replay] DRY_RUN: $NUM_RUNS runs planned, nothing was run"
    exit 0
fi

echo "[replay] analysis"
set +e
(cd "$REPO_ROOT" && in_env "$SPARSESPEC_ENV" python -m replay.analyze --results-dir "$RESULTS_DIR") \
    2>&1 | tee "$LOG_DIR/analyze.log"
ANALYZE_STATUS=${PIPESTATUS[0]}
set -e

echo "[replay] $NUM_RUNS runs, $NUM_FAILED failed${FAILED_RUNS}"
echo "[replay] summary: $RESULTS_DIR/summary.md (analysis exit status $ANALYZE_STATUS)"
[ "$NUM_FAILED" -eq 0 ] && [ "$ANALYZE_STATUS" -eq 0 ]
