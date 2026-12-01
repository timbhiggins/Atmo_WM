#!/bin/bash
#SBATCH -A aikyamlab
#SBATCH -p gpu
#SBATCH --job-name=llava_inference_final
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=250G
#SBATCH --time=70:00:00
#SBATCH --output=logs/preprocess_%j.out
#SBATCH --error=logs/preprocess_%j.err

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

# Run preprocessing
echo "--- Starting diagnostics ---"

export WB2_CACHE=/scratch/hay3fm/wb2_cache      # add to ~/.bashrc and the SLURM scripts

#python Fig2_part1.py --ckpt wb2_precip_best.pt --level_set full_precip \
#    --models hres graphcast_hres_init \
#    --violations moisture_decouple precip_decouple growth_rate drizzle_bias precip_displace rotate_wind \
#--leads 48 72 96 120 144 168 192 216 240 --mode both
#python Fig2_part2.py --json crossmodel_wb2/crossmodel.json

#python Fig3.py --ckpt wb2_precip_best.pt --violations damp_divergence rotate_wind blur damp_extremes z500_decouple #zcol_decouple moisture_decouple precip_decouple moisture_persist precip_persist growth_rate drizzle_bias precip_displace --#n_pairs 1460 --n_boot 1000 --ci 95 \
#    --level_set full_precip
#python Fig4.py --ckpt wb2_precip_best.pt \
#    --level_set full_precip --n_pairs 1460
#python Fig5.py --ckpt wb2_precip_best.pt --level_set full_precip --n_boot 1460 --fdr

#for A in 8 16 32; do for F in 1 0.5 0.25 0.1; do
#  python Fig6_8_part1.py --ckpt wb2_precip_best.pt --level_set full_precip \
#    --models hres graphcast_hres_init --leads 48 72 96 120 144 168 192 216 240 \
#    --violations rotate_wind --mode both --geo_angle $A --geo_fraction $F
#done; done

#run part 2 on run_cpu.slurm


#for D in 4 8 16; do
#  python crossmodel_wb2.py --ckpt wb2_precip_best.pt --level_set full_precip \
#        --models hres graphcast_hres_init --leads 48 72 96 120 144 168 192 216 240 \
#        --n_train_pairs 1500 --violations moisture_decouple precip_decouple --mode both \
#        --decouple_displace $D
#  done

#for THR in 0.3 0.5 0.7; do
#  python crossmodel_wb2.py --ckpt wb2_precip_best.pt --level_set full_precip \
#    --models hres graphcast_hres_init --leads 48 72 96 120 144 168 192 216 240 \
#    --violations precip_persist moisture_persist --mode both \
#    --persist_threshold $THR --refresh
#done


echo "---"
echo "Job finished at $(date)"
