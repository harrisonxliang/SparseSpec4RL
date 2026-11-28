#!/usr/bin/env bash
# Environment for the vLLM BASELINE arm. Run on the A100 Linux box.
#
# IMPORTANT: this is a SEPARATE conda env from the SparseSpec build.
# SparseSpec pins a custom vLLM fork (3rdparty/vllm) and a custom
# FlashInfer; the baseline arm must use STOCK vLLM. Never install both
# into the same env.
set -euo pipefail

ENV_NAME=${ENV_NAME:-verl-baseline}

conda create -n "$ENV_NAME" python=3.11 -y
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# Pinned combo documented as compatible by verl 0.5.x. If this box has a
# wheel problem, the known-good fallback pair is verl==0.4.1 + vllm==0.8.5.post1.
pip install vllm==0.9.1
pip install verl==0.5.0
# Unpinned, pip now resolves packages far newer than vllm 0.9.1 / verl 0.5.0
# (mid-2025): transformers 5.x breaks `import vllm` ("'aimv2' is already used
# by a Transformers config", from 4.54 on), and datasets 5.x needs a
# huggingface_hub that transformers 4.x rejects. Pin a consistent set.
pip install "transformers==4.53.3" "datasets==3.6.0" "pandas==2.3.1" "pyarrow==20.0.0"
# RunPod's PyTorch template sets HF_HUB_ENABLE_HF_TRANSFER=1, and HF downloads
# fail without this package.
pip install hf_transfer

# Required: verl 0.5.0's dp_actor.py imports flash_attn.bert_padding on any
# CUDA machine, so training cannot start without it.
pip install flash-attn --no-build-isolation
python -c "from flash_attn.bert_padding import pad_input" \
    || { echo "ERROR: flash-attn is not importable; verl's actor needs it" >&2; exit 1; }


python -c "import verl, vllm; print('verl', verl.__version__, '| vllm', vllm.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "setup_env: OK — activate with: conda activate $ENV_NAME"
