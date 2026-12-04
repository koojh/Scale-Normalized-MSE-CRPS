import sys
import os
import time
import argparse
import multiprocessing
import torch


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
import BNN_build
import BNN_results
import BNN_main
import BNN_datasets_uci


DATASETS = [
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

METHODS = [
    "faithful",
    "mse_nll:0.5",
    "mse_only",
]


def run_single_uci_job(task_tuple):

    if len(task_tuple) == 10:
        (
            task_idx,
            total_tasks,
            dataset,
            split_idx,
            seed,
            method_str,
            backbone,
            ensemble_M,
            threads_per_worker,
            device_str,
        ) = task_tuple
        smoke = False
    else:
        (
            task_idx,
            total_tasks,
            dataset,
            split_idx,
            seed,
            method_str,
            backbone,
            ensemble_M,
            smoke,
            threads_per_worker,
            device_str,
        ) = task_tuple


    if device_str == "cpu":
        torch.set_num_threads(threads_per_worker)

    loss_cfg = BNN_main.parse_loss_string(method_str)
    is_bounded = (dataset in config.CONFIG.get("tcrps_datasets", []))

    run_key = BNN_results.build_run_key(
        benchmark="uci",
        dataset=dataset,
        scenario="",
        backbone=backbone,
        loss_name=loss_cfg["name"],
        loss_param=str(loss_cfg["param"]) if loss_cfg.get("param") is not None else "",
        eval_dist="normal",
        es_metric="own",
        split_idx=str(split_idx),
        seed=str(seed),
        ablation="none",
    )

    tracker = BNN_results.ResultsTracker("uci", backbone, smoke=smoke, overwrite=False)
    if tracker.has_run(run_key):
        return f"[SKIP] [{task_idx}/{total_tasks}] {dataset} split={split_idx} | {backbone} | {method_str} (already logged)"

    start_t = time.time()
    try:
        data_dict = BNN_datasets_uci.load_uci(dataset, split_idx=split_idx)

        hidden_units = [100] if dataset == "protein" else [50]
        arch_cfg = {
            "hidden_units": hidden_units,
            "n_hidden_layers": 1,
            "batch_size": config.CONFIG.get("uci_batch_size", 256),
            "is_bounded": is_bounded,
        }

        args = argparse.Namespace(
            benchmark="uci",
            backbone=backbone,
            ensemble_M=ensemble_M,
            es_metric="own",
            smoke=smoke,
            overwrite=False,
            save_predictions=False,
            ablation="none",
            hidden_units=hidden_units,
            n_hidden_layers=1,
        )

        device = BNN_build.get_device(device_str)

        BNN_main.execute_job(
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
        elapsed = time.time() - start_t
        return f"[DONE] [{task_idx}/{total_tasks}] {dataset} split={split_idx} | {backbone} | {method_str} in {elapsed:.1f}s"
    except Exception as e:
        elapsed = time.time() - start_t
        return f"[FAIL] [{task_idx}/{total_tasks}] {dataset} split={split_idx} | {backbone} | {method_str} after {elapsed:.1f}s: {e}"
    finally:
        if device_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Run Full E2-UCI Component Ablation Grid (Phase 11)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes (default: 4)")
    parser.add_argument("--threads", type=int, default=2, help="Torch threads per worker process (default: 2)")
    parser.add_argument("--device", type=str, default="cpu", help="Device string ('cpu', 'cuda', or 'mps', default: 'cpu')")
    parser.add_argument("--backbone", type=str, default="mcdropout", choices=["mcdropout", "ensemble"], help="UQ backbone (default: mcdropout)")
    parser.add_argument("--ensemble_M", type=int, default=config.CONFIG.get("ensemble_M", 5), help="Number of ensemble members (default: 5)")
    parser.add_argument("--datasets", type=str, nargs="+", default=DATASETS, help="Datasets to run")
    parser.add_argument("--splits", type=int, nargs="+", default=None, help="Optional subset of split indices to run")
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS, help="Methods to run")
    parser.add_argument("--smoke", action="store_true", help="Run fast 3-epoch smoke test")
    args = parser.parse_args()


    BNN_results.ResultsTracker("uci", args.backbone, smoke=args.smoke, overwrite=False)

    tasks = []
    task_idx = 0

    for ds in args.datasets:
        n_splits = 5 if ds == "protein" else 20
        split_indices = args.splits if args.splits is not None else range(n_splits)
        for split_idx in split_indices:
            if split_idx < 0 or split_idx >= n_splits:
                continue
            seed = 10 * (split_idx + 1)
            for method in args.methods:
                task_idx += 1
                tasks.append((
                    task_idx,
                    None,
                    ds,
                    split_idx,
                    seed,
                    method,
                    args.backbone,
                    args.ensemble_M,
                    args.smoke,
                    args.threads,
                    args.device,
                ))

    total_tasks = len(tasks)

    tasks = [
        (t[0], total_tasks, t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10])
        for t in tasks
    ]

    print("==========================================================================")
    print(f"Full E2-UCI Component Ablation Grid (Phase 11)")
    print(f"Backbone: {args.backbone}" + (f" (M={args.ensemble_M})" if args.backbone == "ensemble" else ""))
    print(f"Datasets: {len(args.datasets)} ({', '.join(args.datasets)}) | Smoke: {args.smoke}")
    print(f"Methods: {len(args.methods)} ({', '.join(args.methods)})")
    print(f"Total Runs: {total_tasks}")
    print(f"Workers: {args.workers} processes (threads/worker: {args.threads}, device: {args.device})")
    print("==========================================================================\n")

    t_start = time.time()
    completed = 0
    skipped = 0
    failed = 0

    mp_ctx = multiprocessing.get_context("spawn") if args.device.startswith("cuda") else multiprocessing
    with mp_ctx.Pool(processes=args.workers) as pool:
        for msg in pool.imap_unordered(run_single_uci_job, tasks):
            if "[SKIP]" in msg:
                skipped += 1
            elif "[DONE]" in msg:
                completed += 1
            elif "[FAIL]" in msg:
                failed += 1
            print(msg, flush=True)

    t_total = time.time() - t_start
    print("\n==========================================================================")
    print(f"Phase 11 E2-UCI Grid Complete!")
    print(f"Total time: {t_total:.1f}s ({t_total/60:.2f} min)")
    print(f"Newly executed: {completed} | Skipped: {skipped} | Failed: {failed}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
