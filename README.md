# Scale-Normalized MSE-CRPS

Official codebase and benchmark data for:

> **Loss Functions for Heteroscedastic Bayesian Neural Networks: Suitability Across Data Conditions and Scale-Normalized MSE--CRPS**  
> Ja-Ho Koo, Korea Water Resources Corporation (K-water)

This repository provides PyTorch implementations of heteroscedastic BNN training objectives (Standard NLL, $\beta$-NLL, Two-Stage NLL, Faithful Regression, Pure CRPS, Two-Stage CRPS, Direct MSE+NLL, and scale-aligned MSE--CRPS hybrids `Hybrid-ep1` and `Hybrid-RMSE`) under Monte Carlo Dropout and Deep Ensembles, together with the benchmark datasets and multi-seed result logs.

## Code Structure

| File | Description |
|---|---|
| `config.py` | Global paths, benchmark settings, and objective configurations |
| `BNN_build.py` | Heteroscedastic MLP / DLinear models and loss functions (`Hybrid-ep1`, `Hybrid-RMSE`, CRPS, tCRPS, $\beta$-NLL, Faithful, NLL) |
| `BNN_ensemble.py` | Deep Ensembles ($K=5$) training and mixture prediction |
| `BNN_indices.py` | Evaluation metrics (RMSE, $\mathrm{RMSE}_\mu$, $\mathrm{MAE}_\sigma$, $W_2$, sample-based and closed-form mixture CRPS, $\mathrm{PICP}_{95}$, $\mathrm{MPIW}_{95}$) |
| `BNN_toy_generator.py` | Synthetic E1 12-cell grid and diagnostic series (D1--D3) generators |
| `BNN_loader.py` | Data loading, splitting, and standardization for synthetic suites |
| `BNN_datasets_uci.py` | Loader for the 9 UCI regression benchmarks and official splits |
| `BNN_datasets_ett.py` | Chronological ETTh1 24-hour multi-step forecasting loader |
| `BNN_results.py` | Unified CSV/NPZ benchmark result logger |
| `BNN_stats.py` | Wilcoxon signed-rank, Holm--Bonferroni, Friedman/Iman--Davenport, and Nemenyi tests |
| `BNN_main.py` | Unified CLI runner for all benchmarks, inference schemes, and backbones (`mlp` / `dlinear`) |
| `prepare_data.py` | Dataset download, deterministic toy generation, and SHA-256 verification |

## Experimental Data

| Path | Description |
|---|---|
| `data_cache/uci/` | 9 UCI regression datasets with official train/test splits (20 splits; 5 splits for Protein) |
| `data_cache/ett/ETTh1.csv` | Hourly Electricity Transformer Temperature (ETTh1) dataset |
| `data_cache/MANIFEST.json` | SHA-256 integrity manifest for benchmark datasets |
| `results/e1/results_{mcdropout,ensemble}.csv` | Multi-seed E1 12-cell benchmark results |
| `results/toy/results_{mcdropout,ensemble}.csv` | Multi-seed diagnostic series (D1--D3) benchmark results |
| `results/uci/results_{mcdropout,ensemble}.csv` | Multi-split UCI 9-dataset benchmark results |
| `results/ett/results_{mcdropout,ensemble,dlinear}.csv` | Multi-seed ETTh1 MLP & DLinear benchmark results |

Synthetic diagnostic `.xlsx` files (`data_cache/toy/`) can be regenerated deterministically with `python prepare_data.py --toy`.

## Quick Start

```bash
pip install -r requirements.txt
```

```bash
python prepare_data.py --toy
python prepare_data.py --verify
python BNN_main.py --benchmark e1 --backbone mcdropout
python BNN_main.py --benchmark uci --all_splits --backbone mcdropout
python BNN_main.py --benchmark ett --backbone mcdropout
python BNN_main.py --benchmark ett --arch_type dlinear --backbone mcdropout
```

By default, `BNN_main.py` runs the 12-objective comparison suite (`nll`, `beta_nll:0.25`, `beta_nll:0.5`, `crps`, `two_stage_nll`, `two_stage_crps`, `faithful`, `mse_nll:0.5`, `hybrid:0.5`, `hybrid_norm_ep1`, `hybrid_rmse`, `mse_only`; `two_stage_nll` is omitted in the logged E1 benchmark results) and automatically skips runs already present in `results/`. Set `BNN_RESULTS_DIR=/path/to/output` (or pass `--overwrite`) to run into a clean directory, use `--backbone ensemble` for Deep Ensembles ($K=5$), `--dry_run` to inspect the run matrix without modifying files, and `--losses` to select specific objectives (e.g., `--losses nll crps hybrid_norm_ep1 hybrid_rmse`).
