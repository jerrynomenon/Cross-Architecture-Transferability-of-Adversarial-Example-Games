#!/bin/bash
#SBATCH --job-name=nb-cifar-aeg
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-3
#SBATCH --output=/home/krama/logs/%x_%A_%a.out
#SBATCH --error=/home/krama/logs/%x_%A_%a.err

set -euo pipefail

module --force purge
module load StdEnv/2023 gcc python/3.11

virtualenv --no-download "$SLURM_TMPDIR/venv"
export TMPDIR="$SLURM_TMPDIR"
source "$SLURM_TMPDIR/venv/bin/activate"

pip install --no-index --upgrade pip
pip install --no-index torch torchvision numpy tqdm matplotlib wandb transformers safetensors huggingface_hub timm

export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_DIR="${SLURM_TMPDIR}/wandb"

cd "${SLURM_SUBMIT_DIR}/aeg_cifar_simplified"
CONFIG=configs/cifar10.json
HYPOTHESES=(H_resnet H_vit H_mixer H_mixed_full)
HYP="${HYPOTHESES[$SLURM_ARRAY_TASK_ID]}"
WANDB_FLAG=()
if [ -n "${WANDB_API_KEY:-}" ]; then
  WANDB_FLAG=(--wandb)
fi

python scripts/train_aeg.py --config "${CONFIG}" --hypothesis "${HYP}" --time-limit-hours 24 "${WANDB_FLAG[@]}"

echo "[nb-cifar-aeg ${HYP}] done"
