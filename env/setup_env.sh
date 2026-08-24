#!/usr/bin/env bash
# Environment setup for OTIL on a 4x L40S node.
#
#   bash env/setup_env.sh
#
# Version pins are not cosmetic. distrifuser requires diffusers 0.24.0, which is also
# the version whose SDXL pipeline exposes callback_on_step_end -- the hook OTIL's
# step-level sync is built on. diffusers 0.24 imports cached_download from
# huggingface_hub, which was removed in hub 0.26, so the hub has to be pinned too.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${OTIL_ENV_NAME:-otil}"
PYTHON_VERSION=3.10

# Some clusters expose the CUDA toolchain through environment modules. The pip wheels
# below ship their own CUDA runtime, so this is only needed if nvcc is required for
# something else. Uncomment if that is how turing is set up.
# module load cuda/12.1

echo "==> project root: ${ROOT}"

if command -v conda >/dev/null 2>&1; then
    echo "==> using conda environment: ${ENV_NAME}"
    eval "$(conda shell.bash hook)"
    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
    fi
    conda activate "${ENV_NAME}"
    ACTIVATE_HINT="conda activate ${ENV_NAME}"
else
    echo "==> conda not found, using venv at ${ROOT}/.venv"
    if [ ! -d "${ROOT}/.venv" ]; then
        python${PYTHON_VERSION} -m venv "${ROOT}/.venv" || python3 -m venv "${ROOT}/.venv"
    fi
    # shellcheck disable=SC1091
    source "${ROOT}/.venv/bin/activate"
    ACTIVATE_HINT="source ${ROOT}/.venv/bin/activate"
fi

python -m pip install --upgrade pip

echo "==> installing torch (cu121 wheels, sm_89 / L40S)"
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

echo "==> installing the diffusion stack"
python -m pip install \
    "diffusers==0.24.0" \
    "transformers==4.36.2" \
    "huggingface_hub==0.20.3" \
    "accelerate==0.25.0" \
    "safetensors==0.4.2" \
    "numpy==1.26.4" \
    "Pillow>=10.0,<11" \
    "tqdm"

echo "==> installing evaluation extras"
python -m pip install "torchmetrics==1.3.2" "lpips==0.1.4"

echo "==> installing distrifuser from source"
mkdir -p "${ROOT}/third_party"
if [ ! -d "${ROOT}/third_party/distrifuser/.git" ]; then
    git clone https://github.com/mit-han-lab/distrifuser.git "${ROOT}/third_party/distrifuser"
fi
DISTRI_COMMIT="$(git -C "${ROOT}/third_party/distrifuser" rev-parse HEAD)"
echo "${DISTRI_COMMIT}" > "${ROOT}/env/distrifuser.lock"
echo "==> distrifuser at ${DISTRI_COMMIT} (recorded in env/distrifuser.lock)"

# --no-deps matters: distrifuser declares unpinned transformers and torch>=2.2, which
# would happily replace the versions installed above.
python -m pip install -e "${ROOT}/third_party/distrifuser" --no-deps

echo "==> smoke test"
python - <<'PYCHECK'
import torch, diffusers, transformers, huggingface_hub, distrifuser
print("torch            ", torch.__version__, "cuda", torch.version.cuda)
print("diffusers        ", diffusers.__version__)
print("transformers     ", transformers.__version__)
print("huggingface_hub  ", huggingface_hub.__version__)
print("cuda available   ", torch.cuda.is_available(), torch.cuda.device_count(), "device(s)")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print("  gpu", i, torch.cuda.get_device_name(i))
from diffusers import StableDiffusionXLPipeline
import inspect
params = inspect.signature(StableDiffusionXLPipeline.__call__).parameters
assert "callback_on_step_end" in params, "diffusers is too old for the OTIL step callback"
print("callback_on_step_end present: OK")
PYCHECK

echo
echo "==> done. activate with:"
echo "    ${ACTIVATE_HINT}"
echo "==> next: python env/fetch_models.py   (once, single process)"
