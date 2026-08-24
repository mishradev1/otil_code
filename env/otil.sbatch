#!/usr/bin/env bash
#SBATCH --job-name=otil-sdxl
#SBATCH --nodelist=node04
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
##SBATCH --partition=EDIT_ME
##SBATCH --account=EDIT_ME

# Uncomment the two SBATCH lines above and fill in the partition/account for turing.
# If the scheduler needs an explicit GPU type, use --gres=gpu:l40s:4 instead.

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"

# ---------------------------------------------------------------- environment --
ENV_NAME="${OTIL_ENV_NAME:-otil}"
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${ENV_NAME}"
else
    # shellcheck disable=SC1091
    source "${ROOT}/.venv/bin/activate"
fi

# module load cuda/12.1   # only if the node needs it

export HF_HOME="${HF_HOME:-/scratch/${USER}/hf}"     # EDIT ME if scratch lives elsewhere
export HF_HUB_OFFLINE=1                              # weights come from env/fetch_models.py
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

# L40S nodes are PCIe, no NVLink. Defaults are usually right; if a run hangs during
# the first collective, re-submit with NCCL_P2P_DISABLE=1 to force shared-memory
# transport and compare.
export NCCL_DEBUG=WARN
# export NCCL_P2P_DISABLE=1

echo "host        : $(hostname)"
echo "gpus        : ${CUDA_VISIBLE_DEVICES:-all}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo

# ----------------------------------------------------------------- the sweep --
# 9 runs: 1 GPU reference + {2,4} GPUs x {guide, otil, balanced, quality}.
python scripts/otil_sweep.py --output_dir results/

# ---------------------------------------------------------------- the metrics --
# Single process, single GPU: PSNR / LPIPS / CLIP against the 1 GPU reference.
python scripts/otil_metrics.py --results_dir results/

echo
echo "=== latency ==="
cat results/latency.csv
echo
echo "=== quality ==="
cat results/quality.csv
