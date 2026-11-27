#!/bin/bash
# setup_env.sh — rebuild a working environment for the world model code
#
# The previous env lived under /scratch, which is purged on a schedule.
# This builds into $HOME by default so it survives. If home quota is tight,
# set ENV_PREFIX to a project or work filesystem — but NOT /scratch.
#
#   bash setup_env.sh
set -e

# CUDA wheel variant. Blackwell (B200, sm_100) needs cu128; cu118 builds
# top out at sm_90 and fail with "no kernel image is available".
#   Ampere A100 (sm_80) / Hopper H100 (sm_90) : cu121 or cu128
#   Blackwell B200 (sm_100)                    : cu128 ONLY
CUDA_VARIANT=${CUDA_VARIANT:-cu128}

ENV_NAME=${ENV_NAME:-wm_${CUDA_VARIANT}}
ENV_PREFIX=${ENV_PREFIX:-$HOME/conda_envs/$ENV_NAME}

echo "building env at: $ENV_PREFIX"
case "$ENV_PREFIX" in
  /scratch*) echo "WARNING: /scratch is purged periodically; the env will"
             echo "         eventually break exactly as the last one did." ;;
esac

source /home/hay3fm/miniconda3/etc/profile.d/conda.sh

# mamba is much faster if present
SOLVER=conda
command -v mamba >/dev/null 2>&1 && SOLVER=mamba

$SOLVER create -y -p "$ENV_PREFIX" python=3.12
conda activate "$ENV_PREFIX"

pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/${CUDA_VARIANT}

# data stack
pip install --no-cache-dir \
    numpy pandas scipy scikit-learn \
    xarray zarr gcsfs fsspec dask \
    matplotlib tqdm

echo
echo "verifying..."
python - <<'PY'
import sys
mods = ["torch", "numpy", "pandas", "scipy", "sklearn",
        "xarray", "zarr", "gcsfs", "matplotlib", "tqdm"]
bad = []
for m in mods:
    try:
        __import__(m)
    except Exception as e:
        bad.append(f"{m}: {e}")
import torch
print(f"python {sys.version.split()[0]}")
print(f"torch  {torch.__version__}  cuda build {torch.version.cuda}")
print(f"compiled architectures: {torch.cuda.get_arch_list()}")
if not any("100" in a for a in torch.cuda.get_arch_list()):
    print("NOTE: no sm_100 kernels -- this build will NOT run on a B200")
print(f"cuda available here: {torch.cuda.is_available()}  "
      f"(False on a login node is expected)")
if bad:
    print("MISSING:"); [print(" ", b) for b in bad]; sys.exit(1)
print("all imports OK")
PY

echo
echo "done. use in SLURM scripts with:"
echo "    conda activate $ENV_PREFIX"
echo
echo "then confirm CUDA on an actual GPU node:"
echo "    srun -A mamalakislab -p gpu --gres=gpu:1 --time=00:10:00 --pty bash"
echo "    conda activate $ENV_PREFIX"
echo "    python preflight.py"
