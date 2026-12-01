#!/bin/bash
#SBATCH -A mamalakislab
#SBATCH -p standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/cache_%j.out
#SBATCH --ntasks=1

echo "Job started on $(hostname) at $(date)"

# 1. Purge modules to avoid conflicts
module purge
module load cuda/11.8.0

# 2. Initialize Conda (Required for Slurm scripts)
# This points to where Conda is usually installed. 
# If this fails, try: source ~/.bashrc
source /home/hay3fm/miniconda3/etc/profile.d/conda.sh
conda activate llama_factory
python Fig6_8_part2.py --json crossmodel_wb2_geo_a8*/crossmodel.json --violation rotate_wind --panel_by geo_angle --line_by geo_fraction --metric paired

echo "Job finished at $(date)"