import argparse
import csv
import multiprocessing
import os
import sys
import time
import torch


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
import BNN_build
import BNN_datasets_ett
import BNN_main
import BNN_results


METHODS = [
    "mse_only",
    "nll",
    "beta_nll:0.5",
    "crps",
    "faithful",
    "hybrid:0.5",
    "hybrid_norm_ep1:0.5",
]

SEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

_GLOBAL_DATA = None


def init_worker(shared_data):

    global _GLOBAL_DATA
    _GLOBAL_DATA = shared_data


def _load_completed_dlinear_keys(skip_dirs: list, save_predictions: bool) -> set:

    completed = set()
    for raw_dir in skip_dirs:
        if not raw_dir:
            continue
        ref_dir = raw_dir if os.path.isabs(raw_dir) else os.path.join(BASE_DIR, raw_dir)
        if not os.path.isdir(ref_dir):
            continue
        base_csv = os.path.join(ref_dir, "ett", "results_dlinear.csv")
        for shard in BNN_results.list_csv_shards(base_csv):
            try:
                with open(shard, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        rk = BNN_results._extract_row_key(row)
                        if save_predictions:
                            safe_key = rk.replace("|", "_").replace(":", "-").replace("/", "_")
                            npz_path = os.path.join(ref_dir, "predictions", "ett", f"{safe_key}.npz")
                            if not BNN_results.sharded_npz_exists(npz_path):
                                continue
                        completed.add(rk)
            except Exception as exc:
                print(f"[WARN] Could not read {shard}: {exc}")
    return completed


def run_single_dlinear_job(task_tuple):

    (
        task_idx,
        total_tasks,
        method_str,
        seed,
        uq_backbone,
        ensemble_M,
        kernel_size,
        dropout_rate,
        smoke,
        save_predictions,
        overwrite,
        threads_per_worker,
        device_str,
    ) = task_tuple

    if device_str == "cpu":
        torch.set_num_threads(threads_per_worker)

    loss_cfg = BNN_main.parse_loss_string(method_str)
    loss_cfg["two_stage_variant"] = "plateau"
    loss_cfg["two_stage_ratio"] = 0.5
    ablation_tag = "dlinear" if uq_backbone == "mcdropout" else "dlinear_ensemble"

    run_key = BNN_results.build_run_key(
        benchmark="ett",
        dataset="ETTh1",
        scenario="MS",
        backbone=uq_backbone,
        loss_name=loss_cfg["name"],
        loss_param=str(loss_cfg["param"]) if loss_cfg.get("param") is not None else "",
        eval_dist="normal",
        es_metric="own",
        split_idx="0",
        seed=str(seed),
        ablation=ablation_tag,
    )

    tracker = BNN_results.ResultsTracker("ett", "dlinear", smoke=smoke, overwrite=False)
    safe_key = run_key.replace("|", "_").replace(":", "-").replace("/", "_")
    npz_path = os.path.join(tracker.base_dir, "predictions", "ett", f"{safe_key}.npz")

    if not overwrite:
        has_csv = tracker.has_run(run_key)
        has_npz = (not save_predictions) or BNN_results.sharded_npz_exists(npz_path)
        if has_csv and has_npz:
            return f"[SKIP] [{task_idx}/{total_tasks}] ETTh1 DLinear | {uq_backbone} | {method_str} | seed={seed} (already logged)"

    start_t = time.time()
    try:
        data_dict = _GLOBAL_DATA if _GLOBAL_DATA is not None else BNN_datasets_ett.load_ett("ETTh1")
        n_channels = len(data_dict["feature_names"])
        seq_len = data_dict["input_dim"] // n_channels

        arch_cfg = {
            "arch_type": "dlinear",
            "seq_len": seq_len,
            "n_channels": n_channels,
            "target_channel": data_dict["target_col_idx"],
            "kernel_size": kernel_size,
            "batch_size": config.CONFIG.get("batch_size", 256),
            "is_bounded": False,
        }

        args = argparse.Namespace(
            benchmark="ett",
            backbone=uq_backbone,
            ensemble_M=ensemble_M,
            dropout_rate=dropout_rate,
            es_metric="own",
            smoke=smoke,
            overwrite=bool(overwrite or save_predictions),
            save_predictions=save_predictions,
            ablation=ablation_tag,
        )

        device = BNN_build.get_device(device_str)

        BNN_main.execute_job(
            benchmark="ett",
            dataset="ETTh1",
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
        elapsed = time.time() - start_t
        return f"[DONE] [{task_idx}/{total_tasks}] ETTh1 DLinear | {uq_backbone} | {method_str} | seed={seed} in {elapsed:.1f}s"
    except Exception as e:
        elapsed = time.time() - start_t
        return f"[FAIL] [{task_idx}/{total_tasks}] ETTh1 DLinear | {uq_backbone} | {method_str} | seed={seed} after {elapsed:.1f}s: {e}"
    finally:
        if device_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Run Phase 3.3 ETTh1 DLinear Multi-Horizon Grid")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes (default: 4)")
    parser.add_argument("--threads", type=int, default=2, help="Torch threads per worker process (default: 2)")
    parser.add_argument("--device", type=str, default="cpu", help="Device string ('cpu', 'cuda', or 'mps', default: 'cpu')")
    parser.add_argument("--uq_backbone", type=str, default="mcdropout", choices=["mcdropout", "ensemble"], help="UQ wrapper around DLinear (default: mcdropout)")
    parser.add_argument("--ensemble_M", type=int, default=config.CONFIG.get("ensemble_M", 5), help="Number of ensemble members if uq_backbone=ensemble (default: 5)")
    parser.add_argument("--kernel_size", type=int, default=25, help="DLinear moving-average decomposition kernel size (default: 25)")
    parser.add_argument("--dropout_rate", type=float, default=None, help="Optional dropout override (default: config dropout_rate)")
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS, help="Loss methods to run")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="List of seeds to execute")
    parser.add_argument("--smoke", action="store_true", help="Run fast 3-epoch smoke test")
    parser.add_argument("--no_save_predictions", action="store_true", help="Disable saving .npz prediction dumps")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite previously completed runs")
    parser.add_argument(
        "--skip_existing_dir",
        type=str,
        nargs="*",
        default=[],
        help="Read-only results directory/directories whose completed DLinear runs should be skipped",
    )
    args = parser.parse_args()

    save_predictions = not args.no_save_predictions


    BNN_results.ResultsTracker("ett", "dlinear", smoke=args.smoke, overwrite=False)

    external_keys = set()
    if not args.overwrite and args.skip_existing_dir:
        external_keys = _load_completed_dlinear_keys(args.skip_existing_dir, save_predictions)
        print(f"Found {len(external_keys)} completed DLinear run(s) in --skip_existing_dir.")

    ablation_tag = "dlinear" if args.uq_backbone == "mcdropout" else "dlinear_ensemble"
    tasks = []
    task_idx = 0
    total_tasks = len(args.methods) * len(args.seeds)
    skipped = 0

    for seed in args.seeds:
        for method in args.methods:
            task_idx += 1
            loss_cfg = BNN_main.parse_loss_string(method)
            loss_param = str(loss_cfg["param"]) if loss_cfg.get("param") is not None else ""
            run_key = BNN_results.build_run_key(
                benchmark="ett",
                dataset="ETTh1",
                scenario="MS",
                backbone=args.uq_backbone,
                loss_name=loss_cfg["name"],
                loss_param=loss_param,
                eval_dist="normal",
                es_metric="own",
                split_idx="0",
                seed=str(seed),
                ablation=ablation_tag,
            )
            if run_key in external_keys:
                print(
                    f"[SKIP] [{task_idx}/{total_tasks}] ETTh1 DLinear | {args.uq_backbone} | {method} | seed={seed} (already in skip_existing_dir)",
                    flush=True,
                )
                skipped += 1
                continue
            tasks.append((
                task_idx,
                total_tasks,
                method,
                seed,
                args.uq_backbone,
                args.ensemble_M,
                args.kernel_size,
                args.dropout_rate,
                args.smoke,
                save_predictions,
                args.overwrite,
                args.threads,
                args.device,
            ))

    print("==========================================================================")
    print("Phase 3.3 ETTh1 DLinear Grid Execution")
    print(f"UQ Backbone: {args.uq_backbone}" + (f" (M={args.ensemble_M})" if args.uq_backbone == "ensemble" else ""))
    print(f"Kernel Size: {args.kernel_size} | Methods: {len(args.methods)} ({', '.join(args.methods)})")
    print(f"Seeds: {len(args.seeds)} ({args.seeds}) | Total Runs: {total_tasks}")
    print(f"Workers: {args.workers} processes (threads/worker: {args.threads}, device: {args.device})")
    print(f"Prediction Dumps: {'Disabled' if not save_predictions else 'Enabled'}")
    print("==========================================================================\n")

    t_start = time.time()
    completed = 0
    failed = 0

    if tasks:
        print("Pre-loading ETTh1 dataset once into memory...")
        shared_data = BNN_datasets_ett.load_ett("ETTh1")

        mp_ctx = multiprocessing.get_context("spawn") if args.device.startswith("cuda") else multiprocessing
        with mp_ctx.Pool(processes=args.workers, initializer=init_worker, initargs=(shared_data,)) as pool:
            for msg in pool.imap_unordered(run_single_dlinear_job, tasks):
                if "[SKIP]" in msg:
                    skipped += 1
                elif "[DONE]" in msg:
                    completed += 1
                elif "[FAIL]" in msg:
                    failed += 1
                print(msg, flush=True)
    else:
        print("All requested DLinear runs are already completed; nothing to execute.")

    t_total = time.time() - t_start
    print("\n==========================================================================")
    print("Phase 3.3 ETTh1 DLinear Complete!")
    print(f"Total time: {t_total:.1f}s ({t_total/60:.2f} min)")
    print(f"Newly executed: {completed} | Skipped: {skipped} | Failed: {failed}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
