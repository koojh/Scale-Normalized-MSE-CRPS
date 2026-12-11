import argparse
import os
import sys
import time
import numpy as np
import torch

import config
import BNN_build
import BNN_indices
import BNN_loader
import BNN_results
import BNN_ensemble
import BNN_datasets_uci
import BNN_datasets_ett

def get_default_loss_list() -> list:

    return [
        {"name": "nll", "param": "", "raw": "nll"},
        {"name": "beta_nll", "param": "0.25", "beta": 0.25, "raw": "beta_nll:0.25"},
        {"name": "beta_nll", "param": "0.5", "beta": 0.5, "raw": "beta_nll:0.5"},
        {"name": "crps", "param": "", "raw": "crps"},
        {"name": "two_stage_nll", "param": "", "raw": "two_stage_nll", "is_two_stage": True},
        {"name": "two_stage_crps", "param": "", "raw": "two_stage_crps", "is_two_stage": True},
        {"name": "faithful", "param": "", "raw": "faithful"},
        {"name": "mse_nll", "param": "0.5", "lam": 0.5, "raw": "mse_nll:0.5"},
        {"name": "hybrid", "param": "0.5", "lam": 0.5, "raw": "hybrid:0.5"},
        {"name": "hybrid_norm_ep1", "param": "0.5", "lam": 0.5, "raw": "hybrid_norm_ep1:0.5"},
        {"name": "hybrid_rmse", "param": "0.5", "lam": 0.5, "raw": "hybrid_rmse:0.5"},
        {"name": "mse_only", "param": "", "raw": "mse_only"},
    ]

def get_de_loss_subset() -> list:

    return get_default_loss_list()

def parse_loss_string(loss_str: str) -> dict:

    parts = loss_str.split(":")
    name = parts[0]
    param = parts[1] if len(parts) > 1 else ""

    cfg = {"name": name, "param": param, "raw": loss_str}
    if name.startswith("two_stage"):
        cfg["is_two_stage"] = True
    if name in ("hybrid", "hybrid_mse", "hybrid_mae", "hybrid_tcrps", "hybrid_tcrps_tmean", "mse_nll", "hybrid_norm", "hybrid_norm_ep1", "hybrid_rmse"):
        lam_val = float(param) if param else 0.5
        cfg["lam"] = lam_val
        cfg["param"] = param if param else f"{lam_val:g}"
    elif name == "beta_nll":
        beta_val = float(param) if param else 0.5
        cfg["beta"] = beta_val
        cfg["param"] = param if param else f"{beta_val:g}"
    return cfg

def get_stage_filepath(stage: int, scenario: str) -> str:

    filenames = {
        1: f"Stage1_Sine_{scenario}.xlsx",
        2: f"Stage2_GARCH_{scenario}.xlsx",
        3: f"Stage3_MackeyGlass_{scenario}.xlsx",
    }
    fname = filenames.get(stage, f"Stage{stage}_{scenario}.xlsx")
    return os.path.join(config.PATHS["toy"], fname)

def execute_job(benchmark: str, dataset: str, scenario: str, split_idx: int, seed: int,
                data_dict: dict, arch_cfg: dict, loss_cfg: dict,
                args, tracker: BNN_results.ResultsTracker, device):

    backbone = args.backbone
    loss_name = loss_cfg["name"]
    loss_param = loss_cfg["param"]
    es_metric = args.es_metric
    is_bounded = arch_cfg.get("is_bounded", False)

    if loss_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean") and not is_bounded:
        print(f"[SKIP] TCRPS loss '{loss_name}' is restricted to {config.CONFIG.get('tcrps_datasets', [])} (current: '{dataset}' / '{scenario}').")
        return

    primary_eval_dist = "truncnormal" if loss_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean") else "normal"
    ablation_tag = getattr(args, "ablation", "none") or "none"

    run_key = BNN_results.build_run_key(
        benchmark=benchmark,
        dataset=dataset,
        scenario=scenario,
        backbone=backbone,
        loss_name=loss_name,
        loss_param=loss_param,
        eval_dist=primary_eval_dist,
        es_metric=es_metric,
        split_idx=str(split_idx),
        seed=str(seed),
        ablation=ablation_tag,
    )

    posthoc_key = None
    if is_bounded and primary_eval_dist == "normal":
        posthoc_key = BNN_results.build_run_key(
            benchmark=benchmark,
            dataset=dataset,
            scenario=scenario,
            backbone=backbone,
            loss_name=loss_name,
            loss_param=loss_param,
            eval_dist="truncnormal_posthoc",
            es_metric=es_metric,
            split_idx=str(split_idx),
            seed=str(seed),
            ablation=ablation_tag,
        )

    if tracker.has_run(run_key) and (posthoc_key is None or tracker.has_run(posthoc_key)) and not args.overwrite:
        print(f"[SKIP] Existing completed run: {run_key}")
        return

    print(f"\n>>> Running job: {run_key}")
    t_start = time.time()
    config.set_seed(seed)

    X_train, y_train = data_dict["X_train"], data_dict["y_train"]
    X_val, y_val = data_dict["X_val"], data_dict["y_val"]
    X_test, y_test = data_dict["X_test"], data_dict["y_test"]
    y_test_orig = data_dict["y_test_orig"]
    target_mean, target_scale = data_dict["target_stats"]
    input_dim = data_dict["input_dim"]
    horizon = data_dict["horizon"]
    true_std_aligned = data_dict.get("true_std")

    loss_cfg = dict(loss_cfg)
    loss_cfg["two_stage_variant"] = getattr(args, "two_stage_variant", "plateau")
    loss_cfg["two_stage_ratio"] = getattr(args, "two_stage_ratio", 0.5)
    if getattr(args, "hybrid_mean_loss", "mse") == "mae" and loss_name in ("hybrid", "hybrid_mse"):
        loss_cfg["mean_loss"] = "mae"

    if is_bounded:
        a_orig = 0.0
        a_std = BNN_build.standardize_bound(a_orig, target_mean, target_scale)
        loss_cfg["a"] = a_std
    else:
        a_std = None

    batch_size = arch_cfg.get("batch_size", config.CONFIG["batch_size"])
    lr = config.CONFIG["lr"]
    weight_decay = config.CONFIG["weight_decay"]
    max_epochs = 3 if args.smoke else config.CONFIG["max_epochs"]

    if getattr(args, "hidden_units", None) is not None:
        hidden_units = list(args.hidden_units)
    else:
        hidden_units = arch_cfg.get("hidden_units", [256, 256])

    if getattr(args, "n_hidden_layers", None) is not None:
        n_hidden_layers = args.n_hidden_layers
        if len(hidden_units) == 1:
            hidden_units = hidden_units * n_hidden_layers
    else:
        n_hidden_layers = arch_cfg.get("n_hidden_layers", len(hidden_units))

    if arch_cfg.get("arch_type") == "dlinear":
        hidden_units_str = f"dlinear_k{arch_cfg.get('kernel_size', 25)}"
        n_hidden_layers = 0
    else:
        hidden_units_str = "x".join(str(u) for u in hidden_units)
    activation_fn = torch.nn.ReLU

    def _build_member_model(dropout_p: float):
        if arch_cfg.get("arch_type") == "dlinear":
            return BNN_build.DLinear_MultiStep(
                input_dim=input_dim,
                seq_len=arch_cfg.get("seq_len", 96),
                n_channels=arch_cfg.get("n_channels", 7),
                target_channel=arch_cfg.get("target_channel", 6),
                horizon=horizon,
                kernel_size=arch_cfg.get("kernel_size", 25),
                dropout_rate=dropout_p,
            )
        return BNN_build.BNN_MultiStep(
            input_dim=input_dim,
            hidden_units=hidden_units,
            dropout_rate=dropout_p,
            horizon=horizon,
            activation_fn=activation_fn,
        )

    curve_cb = lambda d: tracker.record_curve_epoch({
        "run_key": run_key,
        "epoch": d["epoch"],
        "stage": d["stage"],
        "train_loss": d["train_loss"],
        "val_loss_own": d["val_loss_own"],
        "val_mse": d["val_mse"],
        "val_crps": d["val_crps"],
        "val_nll": d["val_nll"],
        "sigma_mean": d["sigma_mean"],
        "sigma_min": d["sigma_min"],
        "grad_norm_mu": d["grad_norm_mu"],
        "grad_norm_logvar": d["grad_norm_logvar"],
        "lr": d["lr"],
    })

    if backbone == "mcdropout":
        dropout_rate = args.dropout_rate if getattr(args, "dropout_rate", None) is not None else config.CONFIG["dropout_rate"]
        mc_samples = 5 if args.smoke else (args.mc_samples if getattr(args, "mc_samples", None) is not None else config.CONFIG["mc_samples"])
        ensemble_M = 1

        model = _build_member_model(dropout_rate).to(device)

        train_loader = BNN_build.create_loader(X_train, y_train, batch_size=batch_size, device=device, shuffle=True)
        val_loader = BNN_build.create_loader(X_val, y_val, batch_size=batch_size, device=device, shuffle=False)

        train_res = BNN_build.train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_cfg=loss_cfg,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            curve_callback=curve_cb,
            es_metric=es_metric,
            device=device,
        )

        diverged = train_res["diverged"]
        n_members_diverged = 1 if diverged else 0
        best_epoch = train_res["best_epoch"]
        total_epochs = train_res["total_epochs"]
        switch_epoch = train_res["switch_epoch"]
        train_time_sec = train_res["train_time_sec"]
        val_crps_best = train_res["val_crps_best"]
        val_loss_best = train_res["val_loss_best"]

        if not diverged:
            predictor = BNN_build.MCDropoutPredictor(model, mc_samples=mc_samples, device=device)
            components_mu, components_var = predictor.predict_components(X_test)
            del predictor
        del model, train_loader, val_loader
        if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    elif backbone == "ensemble":
        ensemble_M = 2 if args.smoke else getattr(args, "ensemble_M", config.CONFIG.get("ensemble_M", 5))
        dropout_rate = args.dropout_rate if getattr(args, "dropout_rate", None) is not None else config.CONFIG.get("ensemble_dropout", 0.0)
        mc_samples = 1

        def member_factory():
            return _build_member_model(dropout_rate)

        ensemble = BNN_ensemble.DeepEnsemble(
            member_factory=member_factory,
            M=ensemble_M,
            base_seed=seed,
            device=device,
        )

        train_res = BNN_ensemble.train_deep_ensemble(
            ensemble=ensemble,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            loss_cfg=loss_cfg,
            base_seed=seed,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            curve_callback=curve_cb,
            es_metric=es_metric,
            device=device,
        )

        diverged = train_res["diverged"]
        n_members_diverged = train_res["n_members_diverged"]
        best_epoch = train_res["best_epoch"]
        total_epochs = train_res["total_epochs"]
        switch_epoch = train_res["switch_epoch"]
        train_time_sec = train_res["train_time_sec"]
        val_crps_best = train_res["val_crps_best"]
        val_loss_best = train_res["val_loss_best"]

        if not diverged:
            components_mu, components_var = ensemble.predict_components(X_test)
        del ensemble
        if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    if diverged:
        row = {
            "benchmark": benchmark,
            "dataset": dataset,
            "scenario": scenario,
            "split_idx": split_idx,
            "seed": seed,
            "backbone": backbone,
            "loss_name": loss_name,
            "loss_param": loss_param,
            "eval_dist": primary_eval_dist,
            "es_metric": es_metric,
            "hidden_units": hidden_units_str,
            "n_hidden_layers": n_hidden_layers,
            "dropout_rate": dropout_rate,
            "mc_samples": mc_samples,
            "ensemble_M": ensemble_M,
            "tcrps_a_std": round(a_std, 6) if a_std is not None else "",
            "ablation": ablation_tag,
            "code_version": BNN_results.get_code_version(),
            "best_epoch": best_epoch,
            "total_epochs": total_epochs,
            "switch_epoch": switch_epoch if switch_epoch is not None else "",
            "train_time_sec": round(train_time_sec, 2),
            "diverged": True,
            "n_members_diverged": n_members_diverged,
            "val_crps_best": "",
            "val_loss_best": "",
            "RMSE": "",
            "NLL_mix": "",
            "NLL_mm": "",
            "CRPS": "",
            "PICP_95": "",
            "MPIW_95": "",
            "Calib_Err": "",
            "Aleatoric_Std_MAE": "",
            "Aleatoric_Std_Corr": "",
            "Horizon_Step": "t+1",
            "CRPS_mean": "",
            "PICP_t+1": "",
            "MPIW_t+1": "",
            "Aleatoric_Std_MAE_t+1": "",
        }
        tracker.record_run(row)
        print(f"[DIVERGED] {run_key} ({train_time_sec:.1f}s)")
        return

    true_mean_aligned = data_dict.get("true_mean")
    eval_res = BNN_indices.evaluate_predictions(
        components_mu=components_mu,
        components_var=components_var,
        y_true_orig=y_test_orig,
        target_scale=target_scale,
        target_mean=target_mean,
        dist=primary_eval_dist,
        a_std=a_std,
        samples_per_component=config.CONFIG.get("samples_per_component", 20),
        true_std=true_std_aligned,
        true_mean=true_mean_aligned,
    )

    row = {
        "benchmark": benchmark,
        "dataset": dataset,
        "scenario": scenario,
        "split_idx": split_idx,
        "seed": seed,
        "backbone": backbone,
        "loss_name": loss_name,
        "loss_param": loss_param,
        "eval_dist": primary_eval_dist,
        "es_metric": es_metric,
        "hidden_units": hidden_units_str,
        "n_hidden_layers": n_hidden_layers,
        "dropout_rate": dropout_rate,
        "mc_samples": mc_samples,
        "ensemble_M": ensemble_M,
        "tcrps_a_std": round(a_std, 6) if a_std is not None else "",
        "ablation": ablation_tag,
        "code_version": BNN_results.get_code_version(),
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
        "switch_epoch": switch_epoch if switch_epoch is not None else "",
        "train_time_sec": round(train_time_sec, 2),
        "diverged": False,
        "n_members_diverged": 0,
        "val_crps_best": round(val_crps_best, 6) if not np.isnan(val_crps_best) else "",
        "val_loss_best": round(val_loss_best, 6) if not np.isnan(val_loss_best) else "",
        "RMSE": round(eval_res["RMSE"], 6),
        "RMSE_mu": round(eval_res["RMSE_mu"], 6) if not np.isnan(eval_res.get("RMSE_mu", float("nan"))) else "",
        "RMSE_mu_hinoise": round(eval_res["RMSE_mu_hinoise"], 6) if not np.isnan(eval_res.get("RMSE_mu_hinoise", float("nan"))) else "",
        "MAE_sigma": round(eval_res["MAE_sigma"], 6) if not np.isnan(eval_res.get("MAE_sigma", float("nan"))) else "",
        "W2": round(eval_res["W2"], 6) if not np.isnan(eval_res.get("W2", float("nan"))) else "",
        "CRPS_cf": round(eval_res["CRPS_cf"], 6) if not np.isnan(eval_res.get("CRPS_cf", float("nan"))) else "",
        "NLL_mix": round(eval_res["NLL_mix"], 6),
        "NLL_mm": round(eval_res["NLL_mm"], 6),
        "CRPS": round(eval_res["CRPS"], 6),
        "PICP_95": round(eval_res["PICP_95"], 6),
        "MPIW_95": round(eval_res["MPIW_95"], 6),
        "Calib_Err": round(eval_res["Calib_Err"], 6),
        "Aleatoric_Std_MAE": round(eval_res["Aleatoric_Std_MAE"], 6) if not np.isnan(eval_res["Aleatoric_Std_MAE"]) else "",
        "Aleatoric_Std_Corr": round(eval_res["Aleatoric_Std_Corr"], 6) if not np.isnan(eval_res["Aleatoric_Std_Corr"]) else "",
        "Horizon_Step": "t+1",
        "CRPS_mean": round(eval_res["CRPS_mean"], 6),
        "PICP_t+1": round(eval_res["PICP_t+1"], 6),
        "MPIW_t+1": round(eval_res["MPIW_t+1"], 6),
        "Aleatoric_Std_MAE_t+1": round(eval_res["Aleatoric_Std_MAE_t+1"], 6) if not np.isnan(eval_res["Aleatoric_Std_MAE_t+1"]) else "",
    }

    tracker.record_run(row)
    print(f"[DONE] {run_key} | CRPS: {eval_res['CRPS']:.4f} | RMSE: {eval_res['RMSE']:.4f} ({train_time_sec:.1f}s)")

    if getattr(args, "save_predictions", False):
        pred_dir = os.path.join(tracker.base_dir, "predictions", benchmark)
        os.makedirs(pred_dir, exist_ok=True)
        safe_key = run_key.replace("|", "_").replace(":", "-").replace("/", "_")
        npz_file = os.path.join(pred_dir, f"{safe_key}.npz")
        BNN_results.save_npz_sharded(
            npz_file,
            pred_mean=eval_res["pred_mean"],
            alea_std=np.sqrt(np.maximum(eval_res["aleatoric_var"], 1e-12)),
            epi_std=np.sqrt(np.maximum(eval_res["epistemic_var"], 1e-12)),
            y_true=y_test_orig,
            mu_true=true_mean_aligned if true_mean_aligned is not None else np.array([]),
            sigma_true=true_std_aligned if true_std_aligned is not None else np.array([]),
        )

    if is_bounded and primary_eval_dist == "normal":
        eval_res_posthoc = BNN_indices.evaluate_predictions(
            components_mu=components_mu,
            components_var=components_var,
            y_true_orig=y_test_orig,
            target_scale=target_scale,
            target_mean=target_mean,
            dist="truncnormal_posthoc",
            a_std=a_std,
            samples_per_component=config.CONFIG.get("samples_per_component", 20),
            true_std=true_std_aligned,
            true_mean=true_mean_aligned,
        )
        row_posthoc = dict(row)
        row_posthoc["eval_dist"] = "truncnormal_posthoc"
        row_posthoc["RMSE"] = round(eval_res_posthoc["RMSE"], 6)
        row_posthoc["RMSE_mu"] = round(eval_res_posthoc["RMSE_mu"], 6) if not np.isnan(eval_res_posthoc.get("RMSE_mu", float("nan"))) else ""
        row_posthoc["RMSE_mu_hinoise"] = round(eval_res_posthoc["RMSE_mu_hinoise"], 6) if not np.isnan(eval_res_posthoc.get("RMSE_mu_hinoise", float("nan"))) else ""
        row_posthoc["MAE_sigma"] = round(eval_res_posthoc["MAE_sigma"], 6) if not np.isnan(eval_res_posthoc.get("MAE_sigma", float("nan"))) else ""
        row_posthoc["W2"] = round(eval_res_posthoc["W2"], 6) if not np.isnan(eval_res_posthoc.get("W2", float("nan"))) else ""
        row_posthoc["CRPS_cf"] = round(eval_res_posthoc["CRPS_cf"], 6) if not np.isnan(eval_res_posthoc.get("CRPS_cf", float("nan"))) else ""
        row_posthoc["NLL_mix"] = round(eval_res_posthoc["NLL_mix"], 6)
        row_posthoc["NLL_mm"] = round(eval_res_posthoc["NLL_mm"], 6)
        row_posthoc["CRPS"] = round(eval_res_posthoc["CRPS"], 6)
        row_posthoc["PICP_95"] = round(eval_res_posthoc["PICP_95"], 6)
        row_posthoc["MPIW_95"] = round(eval_res_posthoc["MPIW_95"], 6)
        row_posthoc["Calib_Err"] = round(eval_res_posthoc["Calib_Err"], 6)
        row_posthoc["Aleatoric_Std_MAE"] = round(eval_res_posthoc["Aleatoric_Std_MAE"], 6) if not np.isnan(eval_res_posthoc["Aleatoric_Std_MAE"]) else ""
        row_posthoc["Aleatoric_Std_Corr"] = round(eval_res_posthoc["Aleatoric_Std_Corr"], 6) if not np.isnan(eval_res_posthoc["Aleatoric_Std_Corr"]) else ""
        row_posthoc["CRPS_mean"] = round(eval_res_posthoc["CRPS"], 6)
        row_posthoc["PICP_t+1"] = round(eval_res_posthoc["PICP_t+1"], 6)
        row_posthoc["MPIW_t+1"] = round(eval_res_posthoc["MPIW_t+1"], 6)
        row_posthoc["Aleatoric_Std_MAE_t+1"] = round(eval_res_posthoc["Aleatoric_Std_MAE_t+1"], 6) if not np.isnan(eval_res_posthoc["Aleatoric_Std_MAE_t+1"]) else ""
        tracker.record_run(row_posthoc)
        print(f"[DONE posthoc] {posthoc_key} | CRPS: {eval_res_posthoc['CRPS']:.4f} | RMSE: {eval_res_posthoc['RMSE']:.4f}")

def run_e1(args, tracker: BNN_results.ResultsTracker, device, loss_list: list):

    means = getattr(args, "e1_means", None) or ["Easy", "Hard"]
    heteros = getattr(args, "e1_heteros", None) or ["Moderate", "Wide"]
    outliers = getattr(args, "e1_outliers", None) or ["Clean", "Outliers_1pct", "Outliers_5pct"]

    seeds = args.seeds if args.seeds is not None else ([10] if args.smoke else config.CONFIG["seeds"])

    print(f"\n=======================================================")
    print(f"Starting E1 Joint-Difficulty Grid: {len(means)}x{len(heteros)}x{len(outliers)} cells, {len(seeds)} seeds, {len(loss_list)} losses")
    print(f"=======================================================\n")

    arch_cfg = {
        "hidden_units": args.hidden_units if getattr(args, "hidden_units", None) is not None else [256, 256],
        "n_hidden_layers": args.n_hidden_layers if getattr(args, "n_hidden_layers", None) is not None else (len(args.hidden_units) if getattr(args, "hidden_units", None) else 2),
        "batch_size": config.CONFIG.get("batch_size", 256),
        "is_bounded": False,
    }

    for m_comp in means:
        for h_ratio in heteros:
            for o_type in outliers:
                cell_name = f"{m_comp}_{h_ratio}_{o_type}"
                for seed in seeds:
                    data_dict = BNN_loader.load_e1_cell_data(
                        mean_complexity=m_comp,
                        hetero_ratio=h_ratio,
                        outlier_type=o_type,
                        seed=seed,
                        n_samples=10000
                    )
                    for loss_cfg in loss_list:
                        execute_job(
                            benchmark="e1",
                            dataset=cell_name,
                            scenario="",
                            split_idx=0,
                            seed=seed,
                            data_dict=data_dict,
                            arch_cfg=arch_cfg,
                            loss_cfg=loss_cfg,
                            args=args,
                            tracker=tracker,
                            device=device
                        )

def run_experiment_job(stage: int, scenario: str, loss_cfg: dict, seed: int,
                       args, tracker: BNN_results.ResultsTracker, device):

    args_copy = argparse.Namespace(**vars(args))
    args_copy.stages = [stage]
    args_copy.scenarios = [scenario]
    args_copy.seeds = [seed]
    run_toy(args_copy, tracker, device, [loss_cfg])

def run_toy(args, tracker: BNN_results.ResultsTracker, device, loss_list: list):

    stages = args.stages
    scenarios = args.scenarios
    seeds = args.seeds if args.seeds is not None else config.CONFIG["seeds"]

    for stage in stages:
        for scenario in scenarios:
            filepath = get_stage_filepath(stage, scenario)
            if not os.path.exists(filepath):
                print(f"[ERROR] Data file not found: {filepath}. Run 'python BNN_toy_generator.py' or 'python prepare_data.py --toy' first.")
                continue

            is_static = (stage == 1)
            if is_static:
                raw_dict = BNN_loader.load_static_toy_data(filepath, horizon_h=1)
                X_train, y_train = raw_dict["X_train"], raw_dict["y_train"]
                X_val, y_val = raw_dict["X_val"], raw_dict["y_val"]
                X_test, y_test = raw_dict["X_test"], raw_dict["y_test"]
                input_dim = raw_dict["input_dim"]
                true_std_aligned = raw_dict["true_std_test"]
                true_mean_aligned = raw_dict.get("true_mean_test")
            else:
                raw_dict = BNN_loader.load_toy_data(filepath, horizon_h=1)
                lookback = 3
                current_horizon = 1
                X_train, y_train = BNN_loader.create_sequences_for_original(raw_dict["train"], raw_dict["target_idx"], lookback, current_horizon)
                X_val, y_val = BNN_loader.create_sequences_for_original(raw_dict["val"], raw_dict["target_idx"], lookback, current_horizon)
                X_test, y_test = BNN_loader.create_sequences_for_original(raw_dict["test"], raw_dict["target_idx"], lookback, current_horizon)
                input_dim = X_train.shape[1]
                true_std_aligned = raw_dict["true_std_test"][lookback : lookback + len(X_test)]
                raw_tm = raw_dict.get("true_mean_test")
                true_mean_aligned = raw_tm[lookback : lookback + len(X_test)] if raw_tm is not None else None

            target_mean, target_scale = raw_dict["target_stats"]
            y_test_orig = y_test * target_scale + target_mean

            if getattr(args, "toy_noise_scale", 1.0) != 1.0:
                scale = float(args.toy_noise_scale)
                if true_std_aligned is not None:
                    true_std_aligned = true_std_aligned * scale
                if true_mean_aligned is not None:
                    true_mean_aligned = (true_mean_aligned - target_mean) * scale + target_mean
                y_train = y_train * scale
                y_val = y_val * scale
                y_test = y_test * scale
                y_test_orig = y_test * target_scale + target_mean

            data_dict = {
                "X_train": X_train,
                "y_train": y_train,
                "X_val": X_val,
                "y_val": y_val,
                "X_test": X_test,
                "y_test": y_test,
                "y_test_orig": y_test_orig,
                "target_stats": (target_mean, target_scale),
                "input_dim": input_dim,
                "horizon": 1,
                "true_std": true_std_aligned,
                "true_mean": true_mean_aligned,
            }

            dataset_name = f"Stage{stage}"
            is_bounded = (
                (scenario == "Truncated") or
                (dataset_name in config.CONFIG.get("tcrps_datasets", [])) or
                (f"{dataset_name}_{scenario}" in config.CONFIG.get("tcrps_datasets", [])) or
                (f"{dataset_name}_Sine_{scenario}" in config.CONFIG.get("tcrps_datasets", []))
            )

            arch_cfg = {
                "hidden_units": args.hidden_units if getattr(args, "hidden_units", None) is not None else [256, 256],
                "n_hidden_layers": args.n_hidden_layers if getattr(args, "n_hidden_layers", None) is not None else (len(args.hidden_units) if getattr(args, "hidden_units", None) else 2),
                "batch_size": config.CONFIG.get("batch_size", 256),
                "is_bounded": is_bounded,
            }

            for loss_cfg in loss_list:
                for seed in seeds:
                    execute_job(
                        benchmark="toy",
                        dataset=dataset_name,
                        scenario=scenario,
                        split_idx=0,
                        seed=seed,
                        data_dict=data_dict,
                        arch_cfg=arch_cfg,
                        loss_cfg=loss_cfg,
                        args=args,
                        tracker=tracker,
                        device=device,
                    )

def run_uci(args, tracker: BNN_results.ResultsTracker, device, loss_list: list):

    datasets = args.datasets if args.datasets is not None else BNN_datasets_uci.UCI_DATASETS

    for dataset in datasets:
        if args.splits is not None:
            splits = args.splits
        elif getattr(args, "all_splits", False):
            n_splits = 5 if dataset == "protein" else 20
            splits = list(range(n_splits))
        else:
            splits = [0]

        is_bounded = (dataset in config.CONFIG.get("tcrps_datasets", []))
        if getattr(args, "hidden_units", None) is not None:
            hidden_units = list(args.hidden_units)
        else:
            hidden_units = [100] if dataset == "protein" else [50]
        n_hidden_layers = args.n_hidden_layers if getattr(args, "n_hidden_layers", None) is not None else len(hidden_units)

        arch_cfg = {
            "hidden_units": hidden_units,
            "n_hidden_layers": n_hidden_layers,
            "batch_size": config.CONFIG.get("uci_batch_size", 256),
            "is_bounded": is_bounded,
        }

        for split_idx in splits:
            seed = (10 * (split_idx + 1)) if (args.seeds is None or len(args.seeds) > 1) else args.seeds[0]
            try:
                data_dict = BNN_datasets_uci.load_uci(dataset, split_idx=split_idx)
            except FileNotFoundError as e:
                print(f"[ERROR] {e}")
                return

            for loss_cfg in loss_list:
                execute_job(
                    benchmark="uci",
                    dataset=dataset,
                    scenario="",
                    split_idx=split_idx,
                    seed=seed,
                    data_dict=data_dict,
                    arch_cfg=arch_cfg,
                    loss_cfg=loss_cfg,
                    args=args,
                    tracker=tracker,
                    device=device,
                )

def run_ett(args, tracker: BNN_results.ResultsTracker, device, loss_list: list):

    datasets = args.datasets if args.datasets is not None else ["ETTh1"]
    seeds = args.seeds if args.seeds is not None else config.CONFIG["seeds"]

    for dataset in datasets:
        try:
            data_dict = BNN_datasets_ett.load_ett(dataset)
        except FileNotFoundError as e:
            print(f"[ERROR] {e}")
            return

        if getattr(args, "arch_type", "mlp") == "dlinear":
            n_channels = len(data_dict["feature_names"])
            seq_len = data_dict["input_dim"] // n_channels
            arch_cfg = {
                "arch_type": "dlinear",
                "seq_len": seq_len,
                "n_channels": n_channels,
                "target_channel": data_dict["target_col_idx"],
                "kernel_size": getattr(args, "kernel_size", 25),
                "batch_size": config.CONFIG.get("batch_size", 256),
                "is_bounded": False,
            }
        else:
            arch_cfg = {
                "hidden_units": args.hidden_units if getattr(args, "hidden_units", None) is not None else [256, 256],
                "n_hidden_layers": args.n_hidden_layers if getattr(args, "n_hidden_layers", None) is not None else (len(args.hidden_units) if getattr(args, "hidden_units", None) else 2),
                "batch_size": config.CONFIG.get("batch_size", 256),
                "is_bounded": False,
            }

        for loss_cfg in loss_list:
            for seed in seeds:
                execute_job(
                    benchmark="ett",
                    dataset=dataset,
                    scenario="MS",
                    split_idx=0,
                    seed=seed,
                    data_dict=data_dict,
                    arch_cfg=arch_cfg,
                    loss_cfg=loss_cfg,
                    args=args,
                    tracker=tracker,
                    device=device,
                )

def _compute_benchmark_plan(bench: str, args, loss_list: list, tracker: BNN_results.ResultsTracker) -> dict:

    backbone = args.backbone
    es_metric = args.es_metric
    ablation_tag = getattr(args, "ablation", "none") or "none"
    total_runs = 0
    remaining_runs = 0

    if bench == "e1":
        means = getattr(args, "e1_means", None) or ["Easy", "Hard"]
        heteros = getattr(args, "e1_heteros", None) or ["Moderate", "Wide"]
        outliers = getattr(args, "e1_outliers", None) or ["Clean", "Outliers_1pct", "Outliers_5pct"]
        seeds = args.seeds if args.seeds is not None else ([10] if args.smoke else config.CONFIG["seeds"])
        for m_comp in means:
            for h_ratio in heteros:
                for o_type in outliers:
                    cell_name = f"{m_comp}_{h_ratio}_{o_type}"
                    for sd in seeds:
                        for l_cfg in loss_list:
                            l_name = l_cfg["name"]
                            if l_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean"):
                                continue
                            total_runs += 1
                            key = BNN_results.build_run_key("e1", cell_name, "", backbone, l_name, l_cfg["param"], "normal", es_metric, "0", str(sd), ablation=ablation_tag)
                            if not tracker.has_run(key):
                                remaining_runs += 1

    elif bench == "toy":
        stages = args.stages
        scenarios = args.scenarios
        seeds = args.seeds if args.seeds is not None else config.CONFIG["seeds"]
        for st in stages:
            for sc in scenarios:
                ds = f"Stage{st}"
                is_bounded = (sc == "Truncated") or (ds in config.CONFIG.get("tcrps_datasets", []))
                for l_cfg in loss_list:
                    l_name = l_cfg["name"]
                    if l_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean") and not is_bounded:
                        continue
                    p_dist = "truncnormal" if l_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean") else "normal"
                    for sd in seeds:
                        total_runs += 1
                        key = BNN_results.build_run_key("toy", ds, sc, backbone, l_name, l_cfg["param"], p_dist, es_metric, "0", str(sd), ablation=ablation_tag)
                        if not tracker.has_run(key):
                            remaining_runs += 1

    elif bench == "uci":
        datasets = args.datasets if args.datasets is not None else BNN_datasets_uci.UCI_DATASETS
        for ds in datasets:
            if args.splits is not None:
                splits = args.splits
            elif getattr(args, "all_splits", False):
                splits = list(range(5 if ds == "protein" else 20))
            else:
                splits = [0]
            is_bounded = (ds in config.CONFIG.get("tcrps_datasets", []))
            for sp in splits:
                sd = (10 * (sp + 1)) if (args.seeds is None or len(args.seeds) > 1) else args.seeds[0]
                for l_cfg in loss_list:
                    l_name = l_cfg["name"]
                    if l_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean") and not is_bounded:
                        continue
                    p_dist = "truncnormal" if l_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean") else "normal"
                    total_runs += 1
                    key = BNN_results.build_run_key("uci", ds, "", backbone, l_name, l_cfg["param"], p_dist, es_metric, str(sp), str(sd), ablation=ablation_tag)
                    if not tracker.has_run(key):
                        remaining_runs += 1

    elif bench == "ett":
        datasets = args.datasets if args.datasets is not None else ["ETTh1"]
        seeds = args.seeds if args.seeds is not None else config.CONFIG["seeds"]
        for ds in datasets:
            for l_cfg in loss_list:
                l_name = l_cfg["name"]
                if l_name in ("tcrps", "hybrid_tcrps", "hybrid_tcrps_tmean"):
                    continue
                for sd in seeds:
                    total_runs += 1
                    key = BNN_results.build_run_key("ett", ds, "MS", backbone, l_name, l_cfg["param"], "normal", es_metric, "0", str(sd), ablation=ablation_tag)
                    if not tracker.has_run(key):
                        remaining_runs += 1

    completed_runs = total_runs - remaining_runs

    if args.smoke:
        sec_per_run = 0.5
    else:
        sec_map = {"e1": 4.0, "toy": 5.0, "uci": 3.5, "ett": 12.0}
        sec_per_run = sec_map.get(bench, 5.0)
        if backbone == "ensemble":
            sec_per_run *= 2.5

    est_remaining_min = (remaining_runs * sec_per_run) / 60.0

    return {
        "benchmark": bench,
        "total": total_runs,
        "completed": completed_runs,
        "remaining": remaining_runs,
        "est_min": est_remaining_min,
    }

def print_dry_run(args, loss_list: list, tracker: BNN_results.ResultsTracker = None):

    target_benchmarks = ["e1", "toy", "uci", "ett"] if args.benchmark == "all" else [args.benchmark]
    plans = []
    tot_total = 0
    tot_completed = 0
    tot_remaining = 0
    tot_est_min = 0.0

    for bench in target_benchmarks:
        b_backbone = "dlinear" if (bench == "ett" and getattr(args, "arch_type", "mlp") == "dlinear") else args.backbone
        if tracker is not None and tracker.benchmark == bench and tracker.backbone == b_backbone:
            b_tracker = tracker
        else:
            b_tracker = BNN_results.ResultsTracker(bench, b_backbone, args.smoke, args.overwrite, read_only=True)
        p = _compute_benchmark_plan(bench, args, loss_list, b_tracker)
        plans.append(p)
        tot_total += p["total"]
        tot_completed += p["completed"]
        tot_remaining += p["remaining"]
        tot_est_min += p["est_min"]

    print("\n========================= DRY RUN EXPERIMENT MATRIX =========================")
    print(f"Backbone       : {args.backbone}")
    print(f"Target Benchmark: {args.benchmark}")
    print(f"Early Stopping : {args.es_metric}")
    print(f"Smoke Mode     : {args.smoke}")
    print(f"Losses ({len(loss_list)})   : {[l['raw'] for l in loss_list]}")
    if "e1" in target_benchmarks:
        e1_m = getattr(args, "e1_means", None) or ["Easy", "Hard"]
        e1_h = getattr(args, "e1_heteros", None) or ["Moderate", "Wide"]
        e1_o = getattr(args, "e1_outliers", None) or ["Clean", "Outliers_1pct", "Outliers_5pct"]
        print(f"E1 Grid        : {len(e1_m)}x{len(e1_h)}x{len(e1_o)} cells | Means: {e1_m} | Heteros: {e1_h} | Outliers: {e1_o}")
    if "toy" in target_benchmarks:
        print(f"Toy Stages     : {args.stages} | Scenarios: {args.scenarios}")
    if "uci" in target_benchmarks:
        uci_ds = args.datasets if args.datasets is not None else BNN_datasets_uci.UCI_DATASETS
        uci_sp = args.splits if args.splits is not None else ("all official" if getattr(args, "all_splits", False) else [0])
        print(f"UCI Datasets   : {uci_ds} | Splits: {uci_sp}")
    if "ett" in target_benchmarks:
        ett_ds = args.datasets if args.datasets is not None else ["ETTh1"]
        ett_sd = args.seeds if args.seeds is not None else config.CONFIG["seeds"]
        print(f"ETT Datasets   : {ett_ds} | Seeds: {ett_sd}")
    print("-----------------------------------------------------------------------------")
    print(f"{'Benchmark':<12} | {'Total Runs':>11} | {'Completed':>10} | {'Remaining':>10} | {'Est. Time':>12}")
    print("-------------+-------------+------------+------------+-------------")
    for p in plans:
        print(f"{p['benchmark']:<12} | {p['total']:>11} | {p['completed']:>10} | {p['remaining']:>10} | {p['est_min']:>10.1f} min")
    if len(plans) > 1:
        print("-------------+-------------+------------+------------+-------------")
        print(f"{'TOTAL':<12} | {tot_total:>11} | {tot_completed:>10} | {tot_remaining:>10} | {tot_est_min:>10.1f} min")
    print("=============================================================================\n")

def main():
    parser = argparse.ArgumentParser(description="BNN Hybrid Loss Experiment Driver")
    parser.add_argument("--benchmark", default="toy", choices=["toy", "uci", "ett", "e1", "all"], help="Target benchmark")
    parser.add_argument("--e1_means", nargs="+", default=None, help="E1 Mean complexity factors: Easy, Hard")
    parser.add_argument("--e1_heteros", nargs="+", default=None, help="E1 Heteroscedastic ratio factors: Moderate, Wide")
    parser.add_argument("--e1_outliers", nargs="+", default=None, help="E1 Contamination factors: Clean, Outliers_1pct, Outliers_5pct")
    parser.add_argument("--backbone", default="mcdropout", choices=["mcdropout", "ensemble"], help="Model backbone")
    parser.add_argument("--ensemble_M", type=int, default=config.CONFIG.get("ensemble_M", 5), help="Number of ensemble members (D4, §8.5)")
    parser.add_argument("--de_full_grid", action="store_true", help="Run full D7 grid for Deep Ensembles instead of D9 subset")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3], help="Stages to evaluate (toy)")
    parser.add_argument("--scenarios", nargs="+", default=["Gaussian_Clean", "Gaussian_Outliers", "MixedNoise"], help="Noise scenarios (toy)")
    parser.add_argument("--datasets", nargs="+", default=None, help="UCI or ETT dataset names")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds")
    parser.add_argument("--splits", type=int, nargs="+", default=None, help="Folds/splits for UCI")
    parser.add_argument("--all_splits", action="store_true", help="Run all official UCI splits (20 for most, 5 for protein)")
    parser.add_argument("--losses", nargs="+", default=None, help="Loss function list (e.g. nll hybrid:0.5 beta_nll:0.25)")
    parser.add_argument("--es_metric", default="own", choices=["own", "crps"], help="Early stopping criterion (D1)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Hardware device")
    parser.add_argument("--smoke", action="store_true", help="Smoke run mode: max 3 epochs, mc_samples 5, saves to results/smoke/")
    parser.add_argument("--dry_run", action="store_true", help="Print experiment matrix and runtime estimates without running")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing runs")

    parser.add_argument("--dropout_rate", type=float, default=None, help="Dropout rate ablation sweep (e.g. 0.05, 0.1, 0.2, 0.3)")
    parser.add_argument("--mc_samples", type=int, default=None, help="MC Dropout forward passes T sweep (e.g. 20, 50, 100, 200)")
    parser.add_argument("--hidden_units", type=int, nargs="+", default=None, help="Hidden units width ablation (e.g. 50, 100, 200)")
    parser.add_argument("--n_hidden_layers", type=int, default=None, help="Hidden layers depth ablation (e.g. 1, 2, 3)")
    parser.add_argument("--two_stage_variant", default="plateau", choices=["plateau", "fixed_ratio", "sigmoid_ramp"], help="Two-stage scheduling variant")
    parser.add_argument("--two_stage_ratio", type=float, default=0.5, help="Two-stage fixed ratio switch fraction (default 0.5)")
    parser.add_argument("--hybrid_mean_loss", default="mse", choices=["mse", "mae"], help="Hybrid location loss: mse or mae (Claim C1 ablation)")
    parser.add_argument("--toy_noise_scale", type=float, default=1.0, help="Toy benchmark noise scale factor (e.g. 0.5, 1.0, 1.5, 2.0)")
    parser.add_argument("--ablation", default="none", help="Ablation identifier tag recorded in results CSV (default 'none')")
    parser.add_argument("--arch_type", default="mlp", choices=["mlp", "dlinear"], help="ETTh1 backbone architecture (mlp or dlinear)")
    parser.add_argument("--kernel_size", type=int, default=25, help="DLinear moving-average decomposition kernel size")
    parser.add_argument("--save_predictions", action="store_true", help="Save compressed .npz prediction dumps")

    args = parser.parse_args()

    if args.benchmark == "ett" and args.arch_type == "dlinear" and args.ablation == "none":
        args.ablation = "dlinear" if args.backbone == "mcdropout" else "dlinear_ensemble"

    if args.losses:
        loss_list = [parse_loss_string(l) for l in args.losses]
    elif args.backbone == "ensemble" and not args.de_full_grid:
        loss_list = get_de_loss_subset()
    else:
        loss_list = get_default_loss_list()

    for l in loss_list:
        l["two_stage_variant"] = args.two_stage_variant
        l["two_stage_ratio"] = args.two_stage_ratio
        if args.hybrid_mean_loss == "mae" and l["name"].startswith("hybrid"):
            l["mean_loss"] = "mae"

    if args.dry_run:
        print_dry_run(args=args, loss_list=loss_list)
        return

    device = BNN_build.get_device(args.device)
    print(f"Executing on device: {device} | Smoke mode: {args.smoke} | Backbone: {args.backbone}")

    benchmarks_to_run = ["e1", "toy", "uci", "ett"] if args.benchmark == "all" else [args.benchmark]
    for bench in benchmarks_to_run:
        b_backbone = "dlinear" if (bench == "ett" and args.arch_type == "dlinear") else args.backbone
        b_tracker = BNN_results.ResultsTracker(
            benchmark=bench,
            backbone=b_backbone,
            smoke=args.smoke,
            overwrite=args.overwrite,
        )
        if bench == "toy":
            run_toy(args=args, tracker=b_tracker, device=device, loss_list=loss_list)
        elif bench == "e1":
            run_e1(args=args, tracker=b_tracker, device=device, loss_list=loss_list)
        elif bench == "uci":
            run_uci(args=args, tracker=b_tracker, device=device, loss_list=loss_list)
        elif bench == "ett":
            run_ett(args=args, tracker=b_tracker, device=device, loss_list=loss_list)

if __name__ == "__main__":
    main()
