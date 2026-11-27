<p align="center">
  <!-- [FILL IN] Optional banner image / logo. Replace the href and src below, or delete this block. -->
  <a href="https://github.com/timbhiggins/Atmo_WM">
    <img src="figures/Fig3.png" alt="Atmo_WM" width="640">
  </a>
</p>

<p align="center">
  <!-- [FILL IN] Optional badges: paper DOI, license, etc. -->
  <!-- <a href="https://doi.org/..."><img src="https://img.shields.io/badge/paper-JAMES-blue"></a> -->
  <!-- <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green"></a> -->
</p>

# Atmo_WM: Can a World Model Help Diagnose Physical Consistency in Weather Forecasts?

A JEPA-style latent world model (**PhysJEPA**) trained on ERA5 that learns a
representation in which physical consistency violations are linearly readable.
The learned "violation directions" are reused to measure how far operational
forecasts (GraphCast, HRES) depart from reanalysis along physically meaningful
axes. The diagnostic is **complementary** to balance equations
rather than a replacement for them.

## Abstract

High-quality forecasts of Earth's atmosphere require predictions that are physically plausible. Although balance equations can be used to diagnose the fidelity of certain properties of atmospheric states (e.g., geostrophic wind relationships and conservation laws), they can be blind to others. In particular, they cannot evaluate the dynamics of variables that are heavily influenced by parameterized phenomena, such as precipitation and specific humidity. This study proposes an interpretable and physically constrained ``world'' model (a neural network trained to represent the joint spatiotemporal evolution of the atmosphere) to test the realism of weather forecasts. The world model has greater accuracy than balance equation diagnostics on 7 of 13 different tested synthetic violations. Further, it was successfully used to detect coupling mismatches of precipitation in Graphcast, a state-of-the-art machine learning weather model, and the physics-based European Center for Medium-Range Weather Forecasts' high-resolution system (HRES) model. In contrast, specific humidity decoupling was rarely detected in either model. These findings indicate that world models can serve as useful tools for assisting in diagnosing deficiencies within operational forecasting systems.

## Key Contributions

- **A physically readable latent world model.** PhysJEPA couples a standard
  forecast objective with gradient-, spectral-, and latent-state-readout terms so
  that physical state is linearly decodable from the latent representation.
- **A controlled violation benchmark.** A hierarchy of synthetic perturbations
  injected into clean ERA5 windows (geostrophic rotation, spectral smoothing,
  moisture/precip decoupling, persistence and evolution-rate errors, and more)
  with matched clean-vs-clean controls.
- **A calibrated violation signal for operational forecasts.** Learned probe
  directions are reused to score GraphCast and HRES against temporally matched
  ERA5, with a per-model null floor from signal-free directions so that generic
  out-of-distribution separation is not mistaken for a physical departure.
- **A complementarity result.** Head-to-head comparison against
  balance diagnostics showing where each approach wins.

## Installation

### Prerequisites
- Python 3.10 or higher  <!-- [VERIFY] set to the version you actually used -->
- CUDA-capable GPU (recommended for training and inference)
- Git

### Setup

1. Clone the repository:
```bash
git clone https://github.com/timbhiggins/Atmo_WM
cd Atmo_WM
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note:** For CUDA support with PyTorch, you may need to install PyTorch
separately based on your CUDA version. Visit
[PyTorch's official website](https://pytorch.org/get-started/locally/) for
installation instructions.

## Contents
- [Data and Model Weights](#data-and-model-weights)
- [Preprocessing](#preprocessing)
- [Train](#train)
- [Figures](#figures)

## Data and Model Weights

### Data
All fields are drawn from [WeatherBench 2](https://weatherbench2.readthedocs.io/)
on a 1.5° global grid:

- **ERA5** — training target and the reanalysis reference for evaluation.
- **GraphCast** (`graphcast_hres_init`) and **HRES** — operational forecasts
  scored at fine lead times.

WeatherBench 2 data are read directly from the public Google Cloud buckets; no
manual download is required beyond cloud read access. See
[`wb2_config.py`](wb2_config.py) for the variable/level sets and bucket paths.

### Model Weights

| Checkpoint | Description | Link |
|---|---|---|
| `wb2_precip_best.pt` | PhysJEPA world model (full precip level set) used for all probing | [FILL IN] |

Download the weights and place them in the repository root (or pass their path via
`--ckpt`).

## Preprocessing

Preprocessing fits a **(month × synoptic-hour) climatology on the training years
only** and caches standardized anomalies, so the training cache, the fitted
climatology, and the model all share one normalization. Precipitation is passed
through a variance-stabilizing `log(1 + p/s)` transform before the climatology is
fit.

```bash
python preprocess_wb2.py --level_set full_precip
```

This writes `climatology_<level_set>.npz` and the cached anomaly arrays to the
cache directory defined in `wb2_config.py`.

## Train

PhysJEPA is trained on ERA5 (1979–2018) with early stopping on the held-out 2020
forecast loss. The configuration used in the paper activates only four loss terms
— forecast, gradient, zonal-spectrum, and latent state-readout — with all
auxiliary terms (masking, JEPA, retrodiction, sequence/advective, adversarial)
disabled:

```bash
python phys_jepa_wb2.py \
    --level_set full_precip --refiner --no_mask_frames \
    --lambda_g 1.0 --lambda_spec 0.01 --lambda_s 1.0 \
    --lambda_d 0 --alpha 0 --beta 0 \
    --lambda_seq 0 --lambda_retro 0 --lambda_mask 0 --lambda_adv 0 \
    --ckpt wb2_precip.pt --loss_log loss_precip.json --workers 0
```

Key architecture/training settings (defaults in `phys_jepa_wb2.py`): 2 spatial +
3 causal-temporal transformer layers, 4 heads, model dim 256 (first 128 dims form
the physical subspace), dropout 0.1; 8-frame (48 h) input window, 6 h horizon;
AdamW (lr 5×10⁻⁴, weight decay 10⁻⁴), cosine schedule, batch size 8, mixed
precision, grad-norm clip 1.0. The released checkpoint trained for 117 epochs on a
single NVIDIA B200.

## Figures

Each figure in the paper is produced by a dedicated script. The cross-model
evaluation (`crossmodel_wb2.py`) is run **first** to write `crossmodel.json`, which
several figure scripts then read so they re-render instantly.

**Step 0 — cross-model evaluation (writes the JSON the figures read):**
```bash
python Fig2_part1.py --ckpt wb2_precip_best.pt --level_set full_precip \
    --models hres graphcast_hres_init \
    --violations moisture_decouple precip_decouple growth_rate drizzle_bias precip_displace rotate_wind \
--leads 48 72 96 120 144 168 192 216 240 --mode both
python Fig2_part2.py --json crossmodel_wb2/crossmodel.json
```

**Figure scripts:**

| Script | Figure |
|---|---|
| [`Fig2_part1.py`](Fig2_part1.py) | Balance diagnostics of forecast fields vs lead time (with bootstrap CI bands) |
| [`Fig2_part2.py`](Fig2_part2.py) | Balance diagnostics of forecast fields vs lead time (with bootstrap CI bands) |
| [`Fig3.py`](Fig3.py) | World model vs balance equations with bootstrap error bars |
| [`Fig4.py`](Fig4.py) | Where physical knowledge emerges across layers, and where it exceeds balance diagnostics |
| [`Fig5.py`](Fig5.py) | Spatial activation maps for synthetic violations with bootstrap significance stippling |
| [`Fig6_8_part1.py`](Fig6_8_part1.py) | Model violation signal with per-model null floors |
| [`Fig6_8_part2.py`](Fig6_8_part2.py) | Model violation signal with per-model null floors |

Example (after Step 0):
See diagnostics.slurm

## License

LICENSE.txt