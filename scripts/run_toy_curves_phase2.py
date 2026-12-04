import os
import sys
import time
import argparse
from multiprocessing import Pool
import pandas as pd
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
import BNN_build
import BNN_results
import BNN_main
import BNN_loader
import BNN_datasets_uci


FIG3_METHODS = [
    "nll",
    "beta_nll:0.5",
    "crps",
    "two_stage_crps",
    "hybrid:0.5",
]

UCI_DATASETS = [
    "boston",
    "concrete",
    "energy",
    "kin8nm",
    "naval",
    "power",
    "protein",
    "wine",
    "yacht",
]


class _Stage1WarmupComplete(Exception):
    pass


def _fig3_target_keys(seeds: list) -> set:
    keys = set()
    for method_str in FIG3_METHODS:
        loss_cfg = BNN_main.parse_loss_string(method_str)
        loss_param = str(loss_cfg["param"]) if loss_cfg.get("param") is not None else ""
        for seed in seeds:
            keys.add(
                BNN_results.build_run_key(
                    benchmark="toy",
                    dataset="Stage1",
                    scenario="Gaussian_Outliers",
                    backbone="mcdropout",
                    loss_name=loss_cfg["name"],
                    loss_param=loss_param,
                    eval_dist="normal",
                    es_metric="own",
                    split_idx="0",
                    seed=str(seed),
                    ablation="none",
                )
            )
    return keys


def _warmup_existing_keys(curves_path: str) -> set:
    if not BNN_results.sharded_csv_exists(curves_path):
        return set()
    df_c = BNN_results.read_sharded_csv(curves_path, usecols=["run_key", "stage"])
    if df_c.empty:
        return set()
    return set(df_c[df_c["stage"] == 1]["run_key"].astype(str).unique())


def _prepare_fig3_files(target_keys: set) -> None:

    tracker = BNN_results.ResultsTracker("toy", "mcdropout", smoke=False, overwrite=False)

    if BNN_results.sharded_csv_exists(tracker.results_path):
        df_res = BNN_results.read_sharded_csv(tracker.results_path, dtype=str, keep_default_na=False)
        if not df_res.empty:
            keys_series = df_res.apply(lambda r: BNN_results._extract_row_key(r.to_dict()), axis=1)
            mask_drop = keys_series.isin(target_keys)
            n_drop = int(mask_drop.sum())
            if n_drop > 0:
                df_keep = df_res[~mask_drop].copy()
                BNN_results.save_sharded_dataframe_csv(df_keep, tracker.results_path)
                print(
                    f"[PREP] Removed {n_drop} target rows from results_mcdropout.csv "
                    f"(preserved {len(df_keep)} rows)."
                )

    if BNN_results.sharded_csv_exists(tracker.curves_path):
        df_curves = BNN_results.read_sharded_csv(tracker.curves_path, dtype=str, keep_default_na=False)
        if not df_curves.empty:
            mask_c = df_curves["run_key"].astype(str).isin(target_keys)
            if mask_c.any():
                df_ckeep = df_curves[~mask_c].copy()
                BNN_results.save_sharded_dataframe_csv(df_ckeep, tracker.curves_path)
                print(f"[PREP] Cleared {int(mask_c.sum())} stale Figure-3 curve rows.")


def _run_fig3_job(task_tuple):
    task_idx, total_tasks, method_str, seed, threads_per_worker, device_str = task_tuple
    if device_str == "cpu":
        torch.set_num_threads(threads_per_worker)

    loss_cfg = BNN_main.parse_loss_string(method_str)
    loss_cfg["two_stage_variant"] = "plateau"
    loss_cfg["two_stage_ratio"] = 0.5

    filepath = BNN_main.get_stage_filepath(1, "Gaussian_Outliers")
    raw_dict = BNN_loader.load_static_toy_data(filepath, horizon_h=1)
    target_mean, target_scale = raw_dict["target_stats"]
    y_test = raw_dict["y_test"]
    data_dict = {
        "X_train": raw_dict["X_train"],
        "y_train": raw_dict["y_train"],
        "X_val": raw_dict["X_val"],
        "y_val": raw_dict["y_val"],
        "X_test": raw_dict["X_test"],
        "y_test": y_test,
        "y_test_orig": y_test * target_scale + target_mean,
        "target_stats": (target_mean, target_scale),
        "input_dim": raw_dict["input_dim"],
        "horizon": 1,
        "true_std": raw_dict["true_std_test"],
    }
    arch_cfg = {
        "hidden_units": [256, 256],
        "n_hidden_layers": 2,
        "batch_size": config.CONFIG.get("batch_size", 256),
        "is_bounded": False,
    }
    args = argparse.Namespace(
        benchmark="toy",
        backbone="mcdropout",
        es_metric="own",
        smoke=False,
        overwrite=False,
        save_predictions=False,
        ablation="none",
        hidden_units=[256, 256],
        n_hidden_layers=2,
        two_stage_variant="plateau",
        two_stage_ratio=0.5,
    )

    tracker = BNN_results.ResultsTracker("toy", "mcdropout", smoke=False, overwrite=False)
    device = BNN_build.get_device(device_str)
    t0 = time.time()
    try:
        BNN_main.execute_job(
            benchmark="toy",
            dataset="Stage1",
            scenario="Gaussian_Outliers",
            split_idx=0,
            seed=seed,
            data_dict=data_dict,
            arch_cfg=arch_cfg,
            loss_cfg=loss_cfg,
            args=args,
            tracker=tracker,
            device=device,
        )
        return f"[DONE] [F1 {task_idx}/{total_tasks}] Stage1|Outliers|{method_str}|seed={seed} ({time.time() - t0:.1f}s)"
    except Exception as e:
        return f"[FAIL] [F1 {task_idx}/{total_tasks}] Stage1|Outliers|{method_str}|seed={seed}: {e}"


def _run_stage1_warmup_job(task_tuple):
    task_idx, total_tasks, benchmark, dataset, scenario, split_idx, seed, threads_per_worker, device_str = task_tuple
    if device_str == "cpu":
        torch.set_num_threads(threads_per_worker)

    loss_cfg = BNN_main.parse_loss_string("two_stage_nll")
    loss_cfg["two_stage_variant"] = "plateau"
    loss_cfg["two_stage_ratio"] = 0.5

    run_key = BNN_results.build_run_key(
        benchmark=benchmark,
        dataset=dataset,
        scenario=scenario,
        backbone="mcdropout",
        loss_name=loss_cfg["name"],
        loss_param="",
        eval_dist="normal",
        es_metric="own",
        split_idx=str(split_idx),
        seed=str(seed),
        ablation="none",
    )

    tracker = BNN_results.ResultsTracker(benchmark, "mcdropout", smoke=False, overwrite=False)
    config.set_seed(seed)
    device = BNN_build.get_device(device_str)

    try:
        if benchmark == "toy":
            filepath = BNN_main.get_stage_filepath(1, scenario)
            raw_dict = BNN_loader.load_static_toy_data(filepath, horizon_h=1)
            X_train, y_train = raw_dict["X_train"], raw_dict["y_train"]
            X_val, y_val = raw_dict["X_val"], raw_dict["y_val"]
            input_dim = raw_dict["input_dim"]
            hidden_units = [256, 256]
            batch_size = config.CONFIG.get("batch_size", 256)
            is_bounded = False
        else:
            data_dict = BNN_datasets_uci.load_uci(dataset, split_idx=split_idx)
            X_train, y_train = data_dict["X_train"], data_dict["y_train"]
            X_val, y_val = data_dict["X_val"], data_dict["y_val"]
            input_dim = data_dict["input_dim"]
            hidden_units = [100] if dataset == "protein" else [50]
            batch_size = config.CONFIG.get("uci_batch_size", 256)
            is_bounded = dataset in config.CONFIG.get("tcrps_datasets", [])

        if is_bounded:
            a_std = BNN_build.standardize_bound(
                0.0, data_dict["target_stats"][0], data_dict["target_stats"][1]
            )
            loss_cfg["a"] = a_std

        model = BNN_build.BNN_MultiStep(
            input_dim=input_dim,
            hidden_units=hidden_units,
            dropout_rate=config.CONFIG["dropout_rate"],
            horizon=1,
            activation_fn=torch.nn.ReLU,
        ).to(device)
        train_loader = BNN_build.create_loader(X_train, y_train, batch_size=batch_size, device=device, shuffle=True)
        val_loader = BNN_build.create_loader(X_val, y_val, batch_size=batch_size, device=device, shuffle=False)

        recorded = []

        def _curve_cb(d):
            if int(d["stage"]) != 1 or int(d["epoch"]) > 25:
                raise _Stage1WarmupComplete()
            recorded.append({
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

        try:
            BNN_build.train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                loss_cfg=loss_cfg,
                lr=config.CONFIG["lr"],
                weight_decay=config.CONFIG["weight_decay"],
                max_epochs=25,
                curve_callback=_curve_cb,
                es_metric="own",
                device=device,
            )
        except _Stage1WarmupComplete:
            pass

        for row in recorded:
            tracker.record_curve_epoch(row)

        return f"[DONE] [S1 {task_idx}/{total_tasks}] {benchmark}|{dataset}|split={split_idx} ({len(recorded)} ep)"
    except Exception as e:
        return f"[FAIL] [S1 {task_idx}/{total_tasks}] {benchmark}|{dataset}|split={split_idx}: {e}"


def main():
    parser = argparse.ArgumentParser(description="Phase 2.3 & 2.5 Curve Recovery")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip_fig3", action="store_true")
    parser.add_argument("--skip_stage1_warmup", action="store_true")
    args = parser.parse_args()

    seeds = config.CONFIG["seeds"]

    if not args.skip_fig3:
        target_keys = _fig3_target_keys(seeds)
        _prepare_fig3_files(target_keys)
        f3_tasks = []
        idx = 0
        total = len(FIG3_METHODS) * len(seeds)
        for method in FIG3_METHODS:
            for seed in seeds:
                idx += 1
                f3_tasks.append((idx, total, method, seed, args.threads, args.device))
        print(f"=== Running {total} Figure-3 (Toy Stage1 Outliers) jobs ===")
        with Pool(processes=args.workers) as pool:
            for msg in pool.imap_unordered(_run_fig3_job, f3_tasks):
                print(msg, flush=True)

    if not args.skip_stage1_warmup:
        toy_tracker = BNN_results.ResultsTracker("toy", "mcdropout", smoke=False, overwrite=False)
        uci_tracker = BNN_results.ResultsTracker("uci", "mcdropout", smoke=False, overwrite=False)
        existing_toy = _warmup_existing_keys(toy_tracker.curves_path)
        existing_uci = _warmup_existing_keys(uci_tracker.curves_path)

        s1_tasks = []
        for seed in seeds:
            rk = BNN_results.build_run_key(
                "toy", "Stage1", "Gaussian_Clean", "mcdropout", "two_stage_nll", "", "normal", "own", "0", str(seed), "none"
            )
            if rk not in existing_toy:
                s1_tasks.append((None, None, "toy", "Stage1", "Gaussian_Clean", 0, seed, args.threads, args.device))

        for ds in UCI_DATASETS:
            n_splits = 5 if ds == "protein" else 20
            for sp in range(n_splits):
                seed = 10 * (sp + 1)
                rk = BNN_results.build_run_key(
                    "uci", ds, "", "mcdropout", "two_stage_nll", "", "normal", "own", str(sp), str(seed), "none"
                )
                if rk not in existing_uci:
                    s1_tasks.append((None, None, "uci", ds, "", sp, seed, args.threads, args.device))

        total_s1 = len(s1_tasks)
        s1_tasks = [(i + 1, total_s1, *t[2:]) for i, t in enumerate(s1_tasks)]
        print(f"=== Running {total_s1} Stage-1 MSE warmup curve jobs (Toy Clean + UCI) ===")
        if total_s1 > 0:
            with Pool(processes=args.workers) as pool:
                for msg in pool.imap_unordered(_run_stage1_warmup_job, s1_tasks):
                    print(msg, flush=True)


if __name__ == "__main__":
    main()
