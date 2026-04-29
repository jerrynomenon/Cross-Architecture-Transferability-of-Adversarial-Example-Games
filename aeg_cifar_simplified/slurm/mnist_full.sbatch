#!/bin/bash
#SBATCH --job-name=nb-mnist-full
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/home/krama/logs/%x_%j.out
#SBATCH --error=/home/krama/logs/%x_%j.err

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
CONFIG=configs/mnist.json
WANDB_FLAG=()
if [ -n "${WANDB_API_KEY:-}" ]; then
  WANDB_FLAG=(--wandb)
fi

python scripts/train_classifiers.py --config "${CONFIG}" --kind surrogate --time-limit-hours 24 "${WANDB_FLAG[@]}"
python scripts/train_classifiers.py --config "${CONFIG}" --kind target    --time-limit-hours 24 "${WANDB_FLAG[@]}"

for HYP in H_resnet H_vit H_mixer H_mixed_full; do
  python scripts/train_aeg.py --config "${CONFIG}" --hypothesis "${HYP}" --time-limit-hours 24 "${WANDB_FLAG[@]}"
done

python scripts/evaluate.py  --config "${CONFIG}" "${WANDB_FLAG[@]}"
python scripts/baselines.py --config "${CONFIG}" "${WANDB_FLAG[@]}"
python scripts/analysis.py  --config "${CONFIG}" "${WANDB_FLAG[@]}"

echo "[nb-mnist-full] done"
