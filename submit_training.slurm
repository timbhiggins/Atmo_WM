#!/bin/bash
#SBATCH -A mamalakislab
#SBATCH -p gpu
#SBATCH --job-name=wm_training
#SBATCH --gres=gpu:b200:1
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=logs/wb2_pre_%j.out
#SBATCH --error=logs/wb2_pre_%j.err

echo "Job started on $(hostname) at $(date)"
echo "---"

# Create logs dir if it doesn't exist
mkdir -p logs

# Purge and load modules
module purge

# Activate the correct conda environment
source /home/hay3fm/miniconda3/etc/profile.d/conda.sh
conda activate llama_factory

# Confirm environment
echo "Python: $(which python)"
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "---"

# Disable Python output buffering so progress appears in .out file
export PYTHONUNBUFFERED=1

LEVEL_SET=core 
python train.py --level_set ${LEVEL_SET} --refiner --resume --workers 2

echo "finish \$(date)"
