#!/usr/bin/env bash
# One command for the whole SparseSpec4RL experiment: build the environments, train both GRPO arms,
# evaluate them on MATH-500, replay rollouts on the saved checkpoints, and draw every figure and table
# the report uses.
#
#   bash run_all.sh                          # everything: about 37 hours on one H100 80GB
#   STAGES=figures bash run_all.sh           # no GPU: redraw the figures from the committed results_h100/
#   STAGES="replay collect figures" bash run_all.sh   # any subset, always run in the order below
#
# Stages, in order:
#   setup             conda envs verl-baseline (stock vLLM) and verl-sparsespec (SparseSpec engine); skipped
#                     for an env that already exists
#   data              MATH levels 3-5 train split and MATH-500 to parquet ($DATA_DIR)
#   train_vllm        100 GRPO steps, stock vLLM rollouts (~16.4 h), then weight-only HF checkpoints
#   train_sparsespec  100 GRPO steps, SparseSpec rollouts with async CPU scheduling (~13.4 h), same
#   eval              MATH-500 pass@1 (4 samples per problem, stock vLLM) at steps 0, 25, 50, 75, 100 (~3.5 h)
#   replay            the same checkpoints and prompts through four engines: vLLM eager, vLLM + CUDA graphs,
#                     vLLM n-gram speculation, SparseSpec (~2 h); writes the replay summary
#   collect           gathers the training and eval outputs into $OUT_DIR, next to the replay results
#   figures           analysis/make_figures.py: figures/*.png and figures/numbers.md (every number in the
#                     report), plus the poster-sized set
#
# Needs: Linux, one NVIDIA H100 80GB (or another GPU with as much memory), conda, a CUDA 12.x toolkit with
# nvcc exported as CUDA_HOME (the SparseSpec engine compiles its kernels on first start), gcc >= 9.3,
# about 120 GB of disk for envs and checkpoints (each verl checkpoint is ~7 GB), and network access to Hugging Face. Use tmux: it runs for
# more than a day. The figures stage alone needs only python3 with numpy and matplotlib.
#
# Outputs: $OUT_DIR (default results_rerun/) has the same layout as results_h100/, the run the report
# used, so the two can be compared file by file. Checkpoints go to $CKPT_ROOT, data to $DATA_DIR
# (defaults in baseline/config/grpo_base.sh).
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$REPO_ROOT"

ALL_STAGES="setup data train_vllm train_sparsespec eval replay collect figures"
STAGES=${STAGES:-$ALL_STAGES}
OUT_DIR=${OUT_DIR:-$REPO_ROOT/results_rerun}
BASELINE_ENV=${BASELINE_ENV:-verl-baseline}
SPARSESPEC_ENV=${SPARSESPEC_ENV:-verl-sparsespec}
CONDA_BIN=${CONDA_BIN:-conda}
PYTHON=${PYTHON:-python3}
# The figure script reads these two run names; the report's runs use seed 0.
VLLM_EXP=vllm_baseline_seed0
SS_EXP=sparsespec_async_seed0

for s in $STAGES; do
    case " $ALL_STAGES " in
        *" $s "*) ;;
        *) echo "[run_all] unknown stage '$s'; stages: $ALL_STAGES" >&2; exit 2 ;;
    esac
done
want() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
say() { echo "[run_all] $(date -u '+%F %T') $*"; }

# shellcheck disable=SC1091
source "$REPO_ROOT/baseline/config/grpo_base.sh"   # MODEL_PATH, DATA_DIR, CKPT_ROOT defaults

in_env() {  # in_env <env> <command...>
    local envname=$1
    shift
    "$CONDA_BIN" run --no-capture-output -n "$envname" env PYTHONPATH="$REPO_ROOT" MODEL_PATH="$MODEL_PATH" \
        DATA_DIR="$DATA_DIR" CKPT_ROOT="$CKPT_ROOT" "$@"
}
env_exists() { "$CONDA_BIN" env list | awk '{print $1}' | grep -qx "$1"; }
need_conda() { command -v "$CONDA_BIN" >/dev/null || { echo "[run_all] conda not found (CONDA_BIN=$CONDA_BIN)" >&2; exit 2; }; }
need_gpu() { nvidia-smi >/dev/null 2>&1 || { echo "[run_all] stage $1 needs an NVIDIA GPU (nvidia-smi failed)" >&2; exit 2; }; }
warn_small_gpu() {  # the report's memory settings were sized for 80 GB
    local mib
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "$mib" ] && [ "$mib" -lt 79000 ]; then
        echo "[run_all] WARNING: GPU 0 has $mib MiB; the runs were sized for an 80 GB H100 and may run out of memory" >&2
    fi
}
need_cuda_home() {
    if [ -z "${CUDA_HOME:-}" ] || [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
        echo "[run_all] stage $1 runs the SparseSpec engine, which compiles its kernels at start:" >&2
        echo "          export CUDA_HOME=<CUDA 12.x toolkit with bin/nvcc> (the line printed by the env build)" >&2
        exit 2
    fi
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset INSTALL_PREFIX PREFIX
}

# Refuse early, not hours in.
if want setup || want data || want train_vllm || want train_sparsespec || want eval || want replay; then
    need_conda
fi
GPU_STAGE=0
for s in train_vllm train_sparsespec eval replay; do want "$s" && { need_gpu "$s"; GPU_STAGE=1; }; done
[ "$GPU_STAGE" = 1 ] && warn_small_gpu
if want train_sparsespec || want replay; then need_cuda_home "train_sparsespec/replay"; fi

say "stages: $STAGES"

if want setup; then
    if env_exists "$BASELINE_ENV"; then
        say "setup: $BASELINE_ENV exists, kept"
    else
        say "setup: building $BASELINE_ENV (stock vLLM 0.9.1 + verl 0.5.0)"
        ENV_NAME="$BASELINE_ENV" bash baseline/setup_env.sh
    fi
    if env_exists "$SPARSESPEC_ENV"; then
        say "setup: $SPARSESPEC_ENV exists, kept"
    else
        say "setup: building $SPARSESPEC_ENV (a clone of $BASELINE_ENV + the SparseSpec engine and patched verl)"
        bash integration/build_sparsespec_env.sh --check
        bash integration/build_sparsespec_env.sh
        bash integration/setup_env.sh "$SPARSESPEC_ENV"
        bash integration/build_sparsespec_env.sh --verify
    fi
fi

if want data; then
    say "data: MATH levels 3-5 + MATH-500 -> $DATA_DIR"
    in_env "$BASELINE_ENV" python baseline/prepare_data.py --out-dir "$DATA_DIR"
fi

if want train_vllm; then
    say "train_vllm: $VLLM_EXP (100 steps)"
    in_env "$BASELINE_ENV" SEED=0 EXP_NAME="$VLLM_EXP" bash baseline/run_seed.sh
    in_env "$BASELINE_ENV" bash baseline/merge_checkpoints.sh "$VLLM_EXP"
fi

if want train_sparsespec; then
    say "train_sparsespec: $SS_EXP (100 steps, async CPU scheduling)"
    in_env "$SPARSESPEC_ENV" CUDA_HOME="$CUDA_HOME" SEED=0 EXP_NAME="$SS_EXP" SPARSESPEC_ASYNC=True \
        bash baseline/run_seed_sparsespec.sh
    in_env "$BASELINE_ENV" bash baseline/merge_checkpoints.sh "$SS_EXP"
fi

if want eval; then
    for exp in "$VLLM_EXP" "$SS_EXP"; do
        say "eval: MATH-500 on every checkpoint of $exp (stock vLLM for both arms)"
        in_env "$BASELINE_ENV" bash baseline/eval_all.sh "$exp"
    done
fi

if want replay; then
    say "replay: steps 25 and 100 of $VLLM_EXP, 2 batches of 64 prompts x 8, four engines"
    mkdir -p "$OUT_DIR/replay"
    RESULTS_DIR="$OUT_DIR/replay/results" LOG_DIR="$OUT_DIR/replay/logs" EXP_NAME="$VLLM_EXP" \
        EXPERIMENTS=headline STEPS="25 100" HEADLINE_BATCHES=2 \
        HEADLINE_ARMS="vllm vllm_graph vllm_ngram sparsespec" \
        SPARSESPEC_ADMISSION=worst_case SPARSESPEC_ASYNC=1 \
        BASELINE_ENV="$BASELINE_ENV" SPARSESPEC_ENV="$SPARSESPEC_ENV" CONDA_BIN="$CONDA_BIN" \
        bash replay/run_replay.sh
fi

if want collect; then
    say "collect: training and eval outputs -> $OUT_DIR"
    mkdir -p "$OUT_DIR/results" "$OUT_DIR/logs"
    shopt -s nullglob
    for exp in "$VLLM_EXP" "$SS_EXP"; do
        [ -f "baseline/results/$exp.timing.csv" ] || { echo "[run_all] missing baseline/results/$exp.timing.csv: run train first" >&2; exit 1; }
        cp "baseline/results/$exp.timing.csv" "$OUT_DIR/results/"
        cp baseline/results/"$exp".step*.math500.jsonl "$OUT_DIR/results/"
        cp "baseline/logs/$exp.log" "$OUT_DIR/logs/"
    done
    for f in baseline/results/math500_summary.jsonl baseline/results/runs.jsonl; do
        [ -f "$f" ] && cp "$f" "$OUT_DIR/results/"
    done
    shopt -u nullglob
fi

if want figures; then
    # Draw from this run's outputs if there are any, else from the committed run the report used.
    if [ -n "${FIG_ROOT:-}" ]; then
        :
    elif [ -f "$OUT_DIR/results/$VLLM_EXP.timing.csv" ]; then
        FIG_ROOT=$OUT_DIR
    else
        FIG_ROOT=$REPO_ROOT/results_h100
    fi
    say "figures: from $FIG_ROOT"
    "$PYTHON" analysis/make_figures.py "$FIG_ROOT"
    "$PYTHON" analysis/make_figures.py "$FIG_ROOT" --poster
    say "figures: $FIG_ROOT/figures/ (numbers.md has every number in the report), $FIG_ROOT/figures_poster/"
fi

say "done"
