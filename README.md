<h1 align="center">VistaCast: Global Subseasonal-to-Seasonal Weather Forecasting with One-Step Generative Ensembles</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41660"><img src="https://img.shields.io/badge/arXiv-2611.41660-b31b1b" alt="arXiv: 2611.41660"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-green" alt="License: GPL-3.0"></a>
</p>

This is the PyTorch implementation of VistaCast. VistaCast couples a deterministic Spherical Fourier Neural Operator with a one-step flow-matching generator to produce 44-day global ensemble forecasts on the 1.5° ERA5 grid.

<div align="center">

![VistaCast architecture](assets/framework.png)

</div>

## Installation

We trained and evaluated VistaCast using Python 3.10, PyTorch 2.7.1 and CUDA 12.8.

```bash
conda env create -f environment.yml
conda activate vistacast
FORCE_CUDA_EXTENSION=1 pip install --no-build-isolation \
    "torch-harmonics @ git+https://github.com/NVIDIA/torch-harmonics.git@9494ac098c8c65d3fcaf638146c4248fc7a08f29"
pip install --no-deps \
    "makani @ git+https://github.com/NVIDIA/makani.git@17a1e704ddb3cd4d8fb6644d901268b5ea89cfc5"
```

torch-harmonics compiles CUDA kernels and needs `nvcc` from a CUDA 12.8 toolkit.

## Data

ERA5 can be downloaded from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) or from the WeatherBench 2 bucket on Google Cloud, [`gs://weatherbench2`](https://console.cloud.google.com/storage/browser/weatherbench2).

Data are read from `data/` by default (set `DATA_ROOT` to use another location).

```
data/
├── era5_1.5deg_full_stored_daily/<year>/<YYYYMMDD>.zarr   # one daily-mean state per file
├── 1.5deg_global_mean_std.zarr                            # <variable>_mean and <variable>_std
├── daily_clim_daily_mean_1981_to_2010_7_dw-240x121_equiangular_with_poles_conservative.zarr
└── static/                                                # land-sea mask and static fields (included)
```

Each daily file holds geopotential, specific humidity, temperature and both wind components on 10 pressure levels, plus the surface variables listed in `vistacast/config.py`.

## Training

```bash
# 1. Deterministic backbone: 17-stage rollout curriculum from 1 to 42 days
bash scripts/run_train.sh

# 2. Forecast residuals of the backbone and the statistics of the noise source
bash scripts/run_dump_forecasts_residual.sh

# 3. One-step generator: pretraining, then the ensemble rollout curriculum
TRAINING_PHASE=pretrain bash scripts/run_flow_residual_train.sh
TRAINING_PHASE=rollout bash scripts/run_flow_residual_train.sh
```

The training scripts automatically use all visible GPUs. Batch sizes may need to be adjusted depending on the available GPU memory.

- **Training:** Set batch sizes, learning rates and the training curriculum in [`scripts/run_train.sh`](scripts/run_train.sh#L114) and [`scripts/run_flow_residual_train.sh`](scripts/run_flow_residual_train.sh#L130).
- **Model:** Edit `model_args` in [`vistacast/configs/vistacast_deterministic.yaml`](vistacast/configs/vistacast_deterministic.yaml#L3) and [`vistacast/configs/vistacast_flow_residual.yaml`](vistacast/configs/vistacast_flow_residual.yaml#L5).

## Evaluation

```bash
# Deterministic backbone, daily leads 1-44 and biweekly windows
bash scripts/run_eval_det.sh

# 50-member ensemble plus control
bash scripts/run_eval_ensemble.sh
```

Scores are written as CSV files under `logs/`, for example `logs/vistacast_ens_colored/eval_ensemble/version_0/`.

## Citation

```bibtex
@misc{hou2026vistacast,
  title         = {{VistaCast}: Global Subseasonal-to-Seasonal Weather Forecasting with One-Step Generative Ensembles},
  author        = {Zhewen Hou and Chuang Wang},
  year          = {2026},
  eprint        = {2611.41660},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.41660}
}
```

## Acknowledgement

The spherical neural operator builds on [makani](https://github.com/NVIDIA/makani) and [torch-harmonics](https://github.com/NVIDIA/torch-harmonics).
The evaluation metrics adapt code from [ChaosBench](https://github.com/leap-stc/ChaosBench) (GPL-3.0).
