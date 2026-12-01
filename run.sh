#!/bin/bash
#SBATCH --job-name=emotion_detection
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:2
#SBATCH --time=10:00:00
#SBATCH --mem=80G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

module purge
module load Python/3.11.5-GCCcore-13.2.0 CUDA/12.1.1

echo "Job started at $(date)"
nvidia-smi || true

cd "$SLURM_SUBMIT_DIR"

export HF_HOME=/scratch/s5598680/hf
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source .venv/bin/activate
python -V

python -u main.py

echo "Job finished at $(date)"